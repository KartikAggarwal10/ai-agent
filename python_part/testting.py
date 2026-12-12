import asyncio
import base64
import json
import os
from datetime import datetime
import httpx
import websockets

HOST = "localhost"
PORT = 8765


# Keep track of connected browser clients so we can push a
# "take a screenshot now" request to them at any time.
# The most recently received screenshot (raw bytes). An LLM-driven
# piece of code elsewhere in your app can just read this whenever it wants.
class helper:
    def __init__(self):
        self.connected_clients = set()
        self.latest_screenshot = None
        self.stored_credentials = {}
        self.pending_doc_id = None

    async def send_message(self, message_type: str, data):
        if not self.connected_clients:
            print("No connected clients")
            return

        print(f"[DEBUG] send_message type={message_type} data_type={type(data)} data={data}")
        message = json.dumps({
            "type": message_type,
            "data": data
        })

        await asyncio.gather(
            *(client.send(message) for client in self.connected_clients)
        )

    async def verify_social_credentials(self, email: str, password: str) -> tuple[bool, str, str]:
        """Verify social email/password against the Posts DB/MCP and return (ok, user_id, message)."""
        # 1. Prefer the live Posts MCP session so its _session is also populated
        try:
            from langraph_agent import mcp_sessions
            posts_session = mcp_sessions.get("posts")
            if posts_session is not None:
                res = await posts_session.call_tool(
                    "login",
                    arguments={"email": email, "password": password},
                )
                raw_text = res.content[0].text if res.content else ""
                try:
                    parsed = json.loads(raw_text)
                except Exception:
                    return False, "", raw_text or "Unexpected response from posts login tool."

                if parsed.get("success") is True and parsed.get("id"):
                    return True, str(parsed["id"]), "Verified against Posts database."
                return False, "", parsed.get("message") or parsed.get("error") or "Invalid email or password."
        except Exception as e:
            print(f"[WARNING] MCP posts login check failed, falling back to direct HTTP: {e}")

        # 2. Direct HTTP fallback against POSTS_API_BASE
        api_base = os.getenv(
            "POSTS_API_BASE_LOGIN",
            "https://social-media-app-seven-fawn.vercel.app/api/",
        ).strip()
        if api_base and not api_base.startswith(("http://", "https://")):
            api_base = f"https://{api_base}"
        if api_base and not api_base.endswith("/"):
            api_base += "/"
        api_key = os.getenv("POSTS_API_KEY", "your-api-key")

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    f"{api_base}login",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={"email": email, "password": password},
                )
                resp.raise_for_status()
                parsed = resp.json()
            if parsed.get("success") is True and parsed.get("id"):
                return True, str(parsed["id"]), "Verified against Posts database."
            return False, "", parsed.get("message") or parsed.get("error") or "Invalid email or password."
        except Exception as e:
            return False, "", f"Could not verify social credentials: {e}"

    async def handler(self, websocket):
        self.connected_clients.add(websocket)
        print(f"Client connected. Total clients: {len(self.connected_clients)}")
        try:
            async for message in websocket:
                data = json.loads(message)

                if data.get("type") == "hello":
                    creds = data.get("credentials")
                    if creds:
                        self.stored_credentials = creds
                        print(f"[INFO] Received credentials from frontend: {list(creds.keys())}")
                    else:
                        print("[INFO] No credentials received from frontend at startup.")

                elif data.get("type") == "init_credentials":
                    credentials = data.get("credentials", {})
                    allowed_fields = {
                        "social_media_user_name",
                        "social_media_password",
                        "ecommerce_user_name",
                        "ecommerce_password",
                    }
                    if not isinstance(credentials, dict) or set(credentials) - allowed_fields:
                        await websocket.send(json.dumps({
                            "type": "credential_error",
                            "message": "Invalid credential fields.",
                        }))
                        continue
                    if any(not isinstance(value, str) or not value for value in credentials.values()):
                        await websocket.send(json.dumps({
                            "type": "credential_error",
                            "message": "Credential fields must be non-empty text.",
                        }))
                        continue

                    social_fields = {
                        "social_media_user_name",
                        "social_media_password",
                    }
                    ecommerce_fields = {
                        "ecommerce_user_name",
                        "ecommerce_password",
                    }
                    has_social_fields = bool(social_fields & credentials.keys())
                    if has_social_fields and not social_fields.issubset(credentials):
                        await websocket.send(json.dumps({
                            "type": "credential_error",
                            "message": "Provide both social account fields together.",
                        }))
                        continue
                    has_ecommerce_fields = bool(ecommerce_fields & credentials.keys())
                    if has_ecommerce_fields and not ecommerce_fields.issubset(credentials):
                        await websocket.send(json.dumps({
                            "type": "credential_error",
                            "message": "Provide both shop account fields together.",
                        }))
                        continue

                    accounts = []
                    if social_fields.issubset(credentials):
                        ok, user_id, msg = await self.verify_social_credentials(
                            credentials["social_media_user_name"],
                            credentials["social_media_password"],
                        )
                        if not ok:
                            await websocket.send(json.dumps({
                                "type": "credential_error",
                                "message": f"Social account verification failed: {msg}",
                            }))
                            continue
                        # Store all three: email, password, and verified user_id
                        self.stored_credentials["social_media_user_name"] = credentials["social_media_user_name"]
                        self.stored_credentials["social_media_password"] = credentials["social_media_password"]
                        self.stored_credentials["social_media_user_id"] = user_id
                        accounts.append(f"social account (verified user_id: {user_id})")

                    if ecommerce_fields.issubset(credentials):
                        self.stored_credentials["ecommerce_user_name"] = credentials["ecommerce_user_name"]
                        self.stored_credentials["ecommerce_password"] = credentials["ecommerce_password"]
                        accounts.append("shop account")

                    await websocket.send(json.dumps({
                        "type": "credentials_saved",
                        "accounts": accounts,
                        "social_media_user_id": self.stored_credentials.get("social_media_user_id", ""),
                        "message": f"Verified and saved credentials for {' and '.join(accounts)}.",
                    }))
                    print(f"[INFO] Credentials verified/saved for: {', '.join(accounts)}")

                elif data.get("type") == "screenshot":
                    await self.handle_screenshot(data["image"])
                elif data.get("type") == "user_interrupt_response":
                    user_payload = data.get("payload")
                    print("Received response from frontend:", user_payload)
                    # Resume graph with the payload
                    from langraph_agent import builder
                    from langgraph.types import Command
                    # Reuse the cached graph so the SAME MemorySaver instance
                    # is always used – avoids Task/ToolStep deserialization errors.
                    if not hasattr(self, "_graph") or self._graph is None:
                        self._graph = builder()
                    graph = self._graph
                    config = {"configurable": {"thread_id": "session_1"}}

                    async for event in graph.astream(Command(resume=user_payload), config=config, stream_mode="updates"):
                        if "__interrupt__" in event:
                            interrupt_payload = event["__interrupt__"][0].value
                            await self.send_message("graph_interrupt", interrupt_payload)
                            break
                elif data.get("type") == "question":
                    question = data.get("question", "")
                    email = data.get("email") or ""
                    user_name = data.get("user_name") or ""
                    print("Question received:", question[:80] if question else "")

                    pending_doc_id = self.pending_doc_id
                    self.pending_doc_id = None

                    await self.start_graph({
                        "user_name": user_name,
                        "email": email,
                        "question": question,
                        "instruction": "",
                        "doc_id": pending_doc_id,
                        "memory_id": None,
                        "screenshot_bytes": None,
                        "tasks": [],
                        "completed_tasks": [],
                        "result": {},
                        "previous_content_needed": [],
                        "need_img": False,
                        # Pass all stored credentials (including social email, password, and user_id)
                        "social_media_user_name": self.stored_credentials.get("social_media_user_name", ""),
                        "social_media_password": self.stored_credentials.get("social_media_password", ""),
                        "social_media_user_id": self.stored_credentials.get("social_media_user_id", ""),
                        "ecommerce_user_name": self.stored_credentials.get("ecommerce_user_name", ""),
                        "ecommerce_password": self.stored_credentials.get("ecommerce_password", ""),
                    })
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self.connected_clients.discard(websocket)
            print(f"Client disconnected. Total clients: {len(self.connected_clients)}")

    async def handle_screenshot(self, image_data_url: str):
        """image_data_url looks like: data:image/png;base64,AAAA..."""
        if "," in image_data_url:
            image_data_url = image_data_url.split(",", 1)[1]

        image_bytes = base64.b64decode(image_data_url)
        self.latest_screenshot = image_bytes
        return image_bytes

    async def request_screenshot(self):
        """
        Call this from ANYWHERE in your Python code whenever the LLM decides
        it wants a fresh look at the screen. Every connected browser tab will
        immediately capture a frame and send it back over the same socket.
        """
        if not self.connected_clients:
            print("No connected clients to request a screenshot from")
            return
        message = json.dumps({"type": "capture_request"})
        await asyncio.gather(*(client.send(message) for client in self.connected_clients))

    async def start_graph(self, initial_input):
        from langraph_agent import builder
        # Always reuse the same compiled graph / MemorySaver instance.
        if not hasattr(self, "_graph") or self._graph is None:
            self._graph = builder()
        graph = self._graph
        config = {"configurable": {"thread_id": "session_1"}}
        print("Starting graph...")
        async for event in graph.astream(initial_input, config=config, stream_mode="updates"):
            if "__interrupt__" in event:
                interrupt_payload = event["__interrupt__"][0].value
                print("Graph interrupted! Sending to frontend:", interrupt_payload)
                await self.send_message("graph_interrupt", interrupt_payload)
                break
            else:
                print("Graph update:", event)

    async def demo_trigger_loop(self):
        """
        Simple demo: type 'capture' + Enter in this terminal to trigger a
        screenshot request.
        """
        loop = asyncio.get_event_loop()
        while True:
            line = await loop.run_in_executor(None, input, "")
            if line.strip().lower() == "capture":
                await self.request_screenshot()
            elif line.strip().lower() == "start":
                await self.start_graph({"tasks": []})

    async def main(self):
        async with websockets.serve(self.handler, HOST, PORT):
            print(f"WebSocket server running on ws://{HOST}:{PORT}")
            print("Type 'capture' + Enter to request a screenshot from connected browsers.")
            await self.demo_trigger_loop()

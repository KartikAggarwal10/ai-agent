"""
MCP Server for Posts Website
Exposes posts API as MCP tools for the agent
"""
import os
import sys
import json
import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent
from pydantic import BaseModel
import httpx

# Load environment variables from posts_server/.env or python_part/.env.local
_THIS_DIR = Path(__file__).resolve().parent
load_dotenv(_THIS_DIR / ".env")
load_dotenv(_THIS_DIR.parent.parent / ".env.local")
load_dotenv()

# Configuration - UPDATE THESE WITH YOUR ACTUAL API ENDPOINTS
POSTS_API_BASE = os.getenv(
    "POSTS_API_BASE",
    "https://social-media-app-seven-fawn.vercel.app/api/",
).strip()
if POSTS_API_BASE and not POSTS_API_BASE.startswith(("http://", "https://")):
    POSTS_API_BASE = f"https://{POSTS_API_BASE}"
if POSTS_API_BASE and not POSTS_API_BASE.endswith("/"):
    POSTS_API_BASE += "/"

POSTS_API_KEY = os.getenv("POSTS_API_KEY", "your-api-key")

# In-memory session state.
# Safe here because this is a stdio server: one process per client connection.
_session: Dict[str, Any] = {
    "user_id": None,
    "token": None,
    "email": None,
    "password": None,  # if your API returns an auth token on login, store that too
}


def require_user_id(explicit_user_id: Optional[str] = None) -> Optional[str]:
    """Return an explicitly verified user_id or the logged-in session user_id."""
    if explicit_user_id:
        _session["user_id"] = explicit_user_id
        return explicit_user_id
    return _session.get("user_id")


class CreatePostParams(BaseModel):
    title: str
    content: str
    author: Optional[str] = None
    tags: Optional[List[str]] = None
    category: str
    cover: str = "https://cdn2.fptshop.com.vn/unsafe/1920x0/filters:format(webp):quality(75)/2024_5_23_638520607014033063_postimage.jpg"
    published: bool = True
    user_id: Optional[str] = None


class GetPostsParams(BaseModel):
    limit: int = 10
    offset: int = 0
    category: Optional[str] = None
    author: Optional[str] = None


class UpdatePostParams(BaseModel):
    post_id: str
    title: Optional[str] = None
    content: Optional[str] = None
    tags: Optional[List[str]] = None
    published: Optional[bool] = None


class DeletePostParams(BaseModel):
    post_id: str


class GetPostParams(BaseModel):
    post_id: str
    email: Optional[str] = None
    password: Optional[str] = None


class loginUserParams(BaseModel):
    email: str
    password: str


class GetUserRequestsParams(BaseModel):
    user_id: Optional[str] = None


class accept_follow_request_tool(BaseModel):
    userId: str
    user_id: Optional[str] = None


async def make_api_request(method: str, endpoint: str, data: Optional[Dict] = None, params: Optional[Dict] = None) -> Dict:
    """Make HTTP request to posts API"""
    headers = {
        "Authorization": f"Bearer {POSTS_API_KEY}",
        "Content-Type": "application/json"
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        url = f"{POSTS_API_BASE}{endpoint}"
        response = await client.request(method, url, headers=headers, json=data, params=params)
        response.raise_for_status()
        return response.json()


server = Server("posts-mcp-server")


## no. of (requests came,followers,followed),see post,see user
@server.list_tools()
async def list_tools() -> List[Tool]:
    return [
        Tool(
            name="create_post",
            description="Create a new post on the posts website",
            inputSchema=CreatePostParams.model_json_schema(),
        ),
        Tool(
            name="get_posts",
            description="Get list of posts with optional filters",
            inputSchema=GetPostsParams.model_json_schema(),
        ),
        Tool(
            name="get_post",
            description="Get a single post by ID (opens post in Playwright browser using email and password)",
            inputSchema=GetPostParams.model_json_schema(),
        ),
        Tool(
            name="login",
            description="Login user and verify credentials against database",
            inputSchema=loginUserParams.model_json_schema(),
        ),
        Tool(
            name="get_user_requests",
            description="Get accounts that have requested to follow the user",
            inputSchema=GetUserRequestsParams.model_json_schema(),
        ),
        Tool(
            name="accept_follow_request",
            description="Accept a follow request from a user",
            inputSchema=accept_follow_request_tool.model_json_schema(),
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]) -> List[TextContent]:
    try:
        if name == "create_post":
            params = CreatePostParams(**arguments)
            user_id = require_user_id(params.user_id)
            if not user_id:
                return [TextContent(type="text", text="Error: Not logged in. Please provide valid social credentials or call the 'login' tool first.")]
            data = params.model_dump(exclude_none=True)
            data["user_id"] = user_id
            print(f"[posts_server] create_post for user_id={user_id}", file=sys.stderr)
            result = await make_api_request("POST", "create_post_mcp", data=data)
            return [TextContent(type="text", text=json.dumps(result, indent=2))]

        elif name == "get_posts":
            params = GetPostsParams(**arguments)
            query_params = params.model_dump(exclude_none=True)
            result = await make_api_request("GET", "get_posts_mcp", params=query_params)
            return [TextContent(type="text", text=json.dumps(result, indent=2))]

        elif name == "get_post":
            params = GetPostParams(**arguments)
            email = params.email or _session.get("email")
            password = params.password if params.password is not None else _session.get("password")

            if not email or not password:
                return [TextContent(type="text", text="Error: Missing email or password for Playwright. Please verify your social credentials first.")]

            print(f"[posts_server] get_post post_id={params.post_id}", file=sys.stderr)

            js_script_path = r"D:\ml_projects_from videos\creating_own_livekit\frontend\src\playwright\seepost.js"

            try:
                cwd = r"D:\ml_projects_from videos\creating_own_livekit\frontend"
                process = await asyncio.create_subprocess_exec(
                    "node", js_script_path, email, password, params.post_id,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=cwd
                )
                stdout, stderr = await process.communicate()

                output = stdout.decode()
                if stderr:
                    output += "\nErrors:\n" + stderr.decode()

                return [TextContent(type="text", text=f"Playwright script executed:\n{output}")]
            except Exception as e:
                return [TextContent(type="text", text=f"Failed to run Playwright script: {str(e)}")]

        elif name == "login":
            params = loginUserParams(**arguments)
            result = await make_api_request(
                "GET",
                "login",
                params={"email": params.email, "password": params.password},
            )
            if result.get("success") is True:
                _session["user_id"] = result.get("id")
                _session["email"] = params.email
                _session["password"] = params.password
            return [TextContent(type="text", text=json.dumps(result, indent=2))]

        elif name == "get_user_requests":
            params = GetUserRequestsParams(**arguments)
            user_id = require_user_id(params.user_id)
            if not user_id:
                return [TextContent(type="text", text="Error: Not logged in. Please provide valid social credentials or call the 'login' tool first.")]
            result = await make_api_request("GET", "get_user_requests_mcp", params={"user": user_id})
            return [TextContent(type="text", text=json.dumps(result, indent=2))]

        elif name == "accept_follow_request":
            params = accept_follow_request_tool(**arguments)
            user_id = require_user_id(params.user_id)
            if not user_id:
                return [TextContent(type="text", text="Error: Not logged in. Please provide valid social credentials or call the 'login' tool first.")]
            data = {"userId": params.userId, "adminId": user_id}
            result = await make_api_request("POST", "accept_follow_request_mcp", data=data)
            return [TextContent(type="text", text=json.dumps(result, indent=2))]

        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]

    except httpx.HTTPStatusError as e:
        return [TextContent(type="text", text=f"API Error: {e.response.status_code} - {e.response.text}")]
    except Exception as e:
        return [TextContent(type="text", text=f"Error: {str(e)}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())

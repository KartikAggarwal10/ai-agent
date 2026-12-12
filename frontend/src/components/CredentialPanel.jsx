import { useState } from "react";
import "./CredentialPanel.css";

const EMPTY_CREDENTIALS = {
    social_media_user_name: "",
    social_media_password: "",
    ecommerce_user_name: "",
    ecommerce_password: "",
};

export default function CredentialPanel({ connected, status, onSave }) {
    const [credentials, setCredentials] = useState(EMPTY_CREDENTIALS);
    const [validationMessage, setValidationMessage] = useState("");

    function updateField(event) {
        const { name, value } = event.target;
        setCredentials((current) => ({ ...current, [name]: value }));
        setValidationMessage("");
    }

    function submitCredentials(event) {
        event.preventDefault();

        const socialUser = credentials.social_media_user_name.trim();
        const socialPassword = credentials.social_media_password;
        const shopUser = credentials.ecommerce_user_name.trim();
        const shopPassword = credentials.ecommerce_password;
        const hasSocialInput = Boolean(socialUser || socialPassword);
        const hasShopInput = Boolean(shopUser || shopPassword);

        if (hasSocialInput && (!socialUser || !socialPassword)) {
            setValidationMessage("Enter both social account fields, or leave both blank.");
            return;
        }
        if (hasShopInput && (!shopUser || !shopPassword)) {
            setValidationMessage("Enter both shop account fields, or leave both blank.");
            return;
        }
        if (!hasSocialInput && !hasShopInput) {
            setValidationMessage("Enter credentials for at least one test account.");
            return;
        }

        const suppliedCredentials = {};
        if (hasSocialInput) {
            suppliedCredentials.social_media_user_name = socialUser;
            suppliedCredentials.social_media_password = socialPassword;
        }
        if (hasShopInput) {
            suppliedCredentials.ecommerce_user_name = shopUser;
            suppliedCredentials.ecommerce_password = shopPassword;
        }

        if (onSave(suppliedCredentials)) {
            setCredentials({ ...EMPTY_CREDENTIALS });
        }
    }

    return (
        <details className="credential-panel" open>
            <summary className="credential-panel__summary">
                <span className="credential-panel__mark" aria-hidden="true">
                    ◈
                </span>
                <span className="credential-panel__heading">
                    <strong>Test account access</strong>
                    <span>Provide credentials for this running session</span>
                </span>
                <span className={`credential-panel__connection${connected ? " is-online" : ""}`}>
                    <span className="credential-panel__dot" />
                    {connected ? "Backend ready" : "Backend offline"}
                </span>
            </summary>

            <form className="credential-panel__form" onSubmit={submitCredentials}>
                <div className="credential-panel__accounts">
                    <fieldset>
                        <legend>Social account</legend>
                        <label>
                            Email
                            <input
                                autoComplete="off"
                                name="social_media_user_name"
                                onChange={updateField}
                                placeholder="Test account email"
                                type="text"
                                value={credentials.social_media_user_name}
                            />
                        </label>
                        <label>
                            Password
                            <input
                                autoComplete="new-password"
                                name="social_media_password"
                                onChange={updateField}
                                placeholder="Social account password"
                                type="password"
                                value={credentials.social_media_password}
                            />
                        </label>
                    </fieldset>

                    <fieldset>
                        <legend>Shop account</legend>
                        <label>
                            Email or username
                            <input
                                autoComplete="off"
                                name="ecommerce_user_name"
                                onChange={updateField}
                                placeholder="Test account email"
                                type="text"
                                value={credentials.ecommerce_user_name}
                            />
                        </label>
                        <label>
                            Password
                            <input
                                autoComplete="new-password"
                                name="ecommerce_password"
                                onChange={updateField}
                                placeholder="Shop account password"
                                type="password"
                                value={credentials.ecommerce_password}
                            />
                        </label>
                    </fieldset>
                </div>

                <div className="credential-panel__footer">
                    <p className="credential-panel__notice">
                        Use test accounts only. Credentials go to the local backend,
                        stay in its process memory, and are not saved in browser storage.
                    </p>
                    <button disabled={!connected} type="submit">
                        Send credentials
                    </button>
                </div>
                <p className="credential-panel__status" aria-live="polite" role="status">
                    {validationMessage || status}
                </p>
            </form>
        </details>
    );
}

import os

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = ["https://www.googleapis.com/auth/gmail.send"]

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CREDENTIALS_FILE = os.path.join(BASE_DIR, "credentials.json")
TOKEN_FILE = os.path.join(BASE_DIR, "token.json")


def _save(creds) -> None:
    with open(TOKEN_FILE, "w", encoding="utf-8") as f:
        f.write(creds.to_json())


def login():
    """One-time login. Opens a browser. Run:  python -m app.services.gmail_auth"""
    flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
    creds = flow.run_local_server(port=0)
    _save(creds)
    return creds


def get_gmail_service():
    """Build the Gmail client from the saved token. Never opens a browser."""
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            _save(creds)
        except RefreshError:
            creds = None  # refresh token expired or revoked

    if not creds or not creds.valid:
        raise RuntimeError(
            "Gmail is not logged in. Run:  python -m app.services.gmail_auth"
        )

    return build("gmail", "v1", credentials=creds, cache_discovery=False)


if __name__ == "__main__":
    login()
    print("Login done. token.json saved.")
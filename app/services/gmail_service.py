import base64
from email.message import EmailMessage

from app.services.gmail_auth import get_gmail_service

MAX_SUBJECT = 150
MAX_BODY = 5000


def send_email(to_email: str, subject: str, body: str) -> dict:
    """Send a plain-text email from the logged-in Gmail account."""
    if "@" not in to_email or any(c in to_email for c in "\r\n, "):
        raise ValueError("Invalid recipient address")
    if not subject.strip() or "\r" in subject or "\n" in subject:
        raise ValueError("Subject must be a single non-empty line")
    if len(subject) > MAX_SUBJECT or len(body) > MAX_BODY:
        raise ValueError("Subject or body is too long")

    service = get_gmail_service()

    message = EmailMessage()
    message.set_content(body)
    message["To"] = to_email
    message["Subject"] = subject

    raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
    sent = service.users().messages().send(userId="me", body={"raw": raw}).execute()

    return {"id": sent.get("id"), "thread_id": sent.get("threadId")}
"""Tools for HR email drafting and sending.

These tools are executed through LangGraph ToolNode.
The drafting and sending tools are registered separately in graph.py
to ensure that an email cannot be sent before user approval.
"""

import json
import os

from langchain_core.tools import tool

from app.agent.llm import get_llm
from app.services.gmail_service import send_email


@tool
def draft_hr_email(question: str, context: str) -> str:
    """Generate an HR escalation email draft using the user's question
    and the available policy context.

    Args:
        question: The original question asked by the user.
        context: Information explaining why HR assistance is required.

    Returns:
        A JSON string containing the draft status, recipient,
        subject, body, and error information if applicable.
    """

    try:
        # Read the HR recipient from the environment configuration.
        hr_email = os.getenv("LEGAL_EMAIL")

        if not hr_email:
            raise ValueError(
                "LEGAL_EMAIL is not configured in the .env file."
            )

        # Obtain the configured language model.
        llm = get_llm()

        # Prepare instructions for generating a professional email.
        prompt = f"""
        You are an assistant helping employees communicate with HR.

        Draft a professional and concise HR escalation email.

        User's question:
        {question}

        Available policy context:
        {context}

        Follow this exact output format:

        SUBJECT: <email subject>

        BODY:
        <email body>

        Do not invent company policies or facts.
        Clearly explain why HR clarification is required.
        """

        # Generate the email draft.
        response = llm.invoke(prompt)

        # Extract the generated text.
        response_text = response.content.strip()

        # Separate the subject and body.
        if "BODY:" not in response_text:
            raise ValueError(
                "The LLM did not generate the expected email format."
            )

        subject_part, body_part = response_text.split(
            "BODY:",
            1
        )

        subject = subject_part.replace(
            "SUBJECT:",
            ""
        ).strip()

        body = body_part.strip()

        # Validate the generated draft.
        if not subject or not body:
            raise ValueError(
                "The generated email subject or body is empty."
            )

        return json.dumps({
            "status": "drafted",
            "to": hr_email,
            "subject": subject,
            "body": body,
            "error": None
        })

    except Exception as error:

        # Return errors in a consistent JSON format.
        return json.dumps({
            "status": "failed",
            "to": None,
            "subject": None,
            "body": None,
            "error": str(error)
        })


@tool
def send_hr_email(
    to_email: str,
    subject: str,
    body: str
) -> str:
    """Send an HR escalation email through the Gmail API.

    This tool must only be executed after the user explicitly
    approves the generated email draft.

    Args:
        to_email: Recipient email address.
        subject: Approved email subject.
        body: Approved email body.

    Returns:
        A JSON string containing the sending status and Gmail
        response details, or error information.
    """

    try:
        # Validate the email details before sending.
        if not to_email or not to_email.strip():
            raise ValueError("Recipient email address is missing.")

        if not subject or not subject.strip():
            raise ValueError("Email subject cannot be empty.")

        if not body or not body.strip():
            raise ValueError("Email body cannot be empty.")

        # Send the email using the existing Gmail service.
        result = send_email(
            to_email=to_email,
            subject=subject,
            body=body
        )

        return json.dumps({
            "status": "sent",
            "to": to_email,
            "subject": subject,
            "message_id": result.get("id"),
            "thread_id": result.get("threadId"),
            "error": None
        })

    except Exception as error:

        # Return the sending failure without crashing the graph.
        return json.dumps({
            "status": "failed",
            "to": to_email,
            "subject": subject,
            "message_id": None,
            "thread_id": None,
            "error": str(error)
        })


# Keep the tools available as a collection for convenient reference.
# graph.py will register each tool in its own separate ToolNode.
email_tools = [
    draft_hr_email,
    send_hr_email
]
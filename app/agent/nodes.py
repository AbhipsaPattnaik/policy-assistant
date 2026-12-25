"""Nodes of the Agentic RAG graph.

Each node performs one specific operation and returns only the
state keys that it modifies.

The workflow includes:
1. Guardrails and question contextualization.
2. Hybrid document retrieval and relevance grading.
3. Answer generation and grounding verification.
4. HR email drafting through a LangGraph ToolNode.
5. Human approval through interrupt().
6. Email sending through a separate LangGraph ToolNode.
7. Conversation memory and summarization.
"""

import json
from functools import lru_cache
from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
)

from langgraph.types import interrupt

from app.agent.llm import get_llm
from app.agent.state import AgentState
from app.agent.tools import (
    draft_hr_email,
    send_hr_email,
)
from app.config import MAX_QUESTION_LEN, TOP_K
from app.search import Search


# Standard response when no reliable policy answer is available.
NO_ANSWER = "I could not find a reliable answer in the policy documents."

# Number of recent messages to retain in conversation history.
KEEP_MESSAGES = 6


# ============================================================
# SHARED HELPER FUNCTIONS
# ============================================================


@lru_cache(maxsize=1)
def get_search() -> Search:
    """
    Create the hybrid search object once and reuse it.

    Returns:
        Search: Initialized hybrid search object.
    """
    return Search()


def _ask(prompt: str) -> str:
    """
    Send a prompt to the LLM and return its response as text.

    Args:
        prompt: Prompt to send to the model.

    Returns:
        str: Generated response.
    """
    return get_llm().invoke(prompt).content.strip()


def _context(state: AgentState) -> str:
    """
    Combine retrieved documents into a readable context.

    Policy name and page number are included so that the
    generated answer can cite its sources.

    Args:
        state: Current graph state.

    Returns:
        str: Combined document context.
    """
    return "\n\n".join(
        f"[{d.metadata.get('policy')}, page {d.metadata.get('page')}]\n"
        f"{d.page_content}"
        for d in state.get("documents", [])
    )


def _chat(messages: list) -> str:
    """
    Convert conversation messages into readable text.

    Args:
        messages: List of conversation messages.

    Returns:
        str: Formatted conversation history.
    """
    return "\n".join(
        f"{m.type}: {m.content}"
        for m in messages
    )


def _create_tool_call(tool, arguments: dict) -> AIMessage:
    """
    Construct an AIMessage containing a tool call.

    ToolNode reads this AIMessage and executes the requested
    @tool-decorated function.

    Args:
        tool: LangChain tool object.
        arguments: Arguments required by the tool.

    Returns:
        AIMessage: Message containing the tool call.
    """
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": tool.name,
                "args": arguments,
                "id": str(uuid4()),
                "type": "tool_call",
            }
        ],
    )


def _read_tool_result(state: AgentState) -> dict:
    """
    Read and decode the latest ToolMessage result.

    The tools return JSON strings. This helper converts the
    latest result into a Python dictionary.

    Args:
        state: Current graph state.

    Returns:
        dict: Decoded tool result.

    Raises:
        ValueError: If no result exists or the result is invalid.
    """
    messages = state.get("tool_messages", [])

    if not messages:
        raise ValueError("No tool execution result was found.")

    content = messages[-1].content

    if isinstance(content, dict):
        return content

    if not isinstance(content, str):
        raise ValueError("Unexpected tool result format.")

    try:
        result = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Could not decode the tool result."
        ) from error

    if not isinstance(result, dict):
        raise ValueError("Tool result must be a JSON object.")

    return result


# ============================================================
# RAG NODES
# ============================================================


def guardrail(state: AgentState) -> dict:
    """
    Validate the user's question and reset per-question values.

    This node also clears previous email escalation information
    and temporary tool messages so that a new question cannot
    accidentally reuse an earlier email draft or tool result.
    """

    question = state.get("question", "").strip()

    if not question:
        return {
            "answer": "Please enter a question."
        }

    if len(question) > MAX_QUESTION_LEN:
        return {
            "answer": f"Keep it under {MAX_QUESTION_LEN} characters."
        }

    return {
        "search_query": question,
        "documents": [],
        "relevant": False,
        "answer": "",
        "grounded": False,
        "rewrites": 0,
        "regenerations": 0,

        # Clear temporary ToolNode communication.
        "tool_messages": [],

        # Reset email escalation information.
        "email_to": "",
        "email_subject": "",
        "email_body": "",
        "email_draft_status": "",
        "email_approved": False,
        "email_result": {},
    }


def contextualize(state: AgentState) -> dict:
    """
    Convert a follow-up question into a standalone question.

    Previous messages and the running summary are used
    to understand the context of the current question.
    """

    history = state.get("messages", [])
    summary = state.get("summary", "")
    question = state["question"]

    if history or summary:
        question = _ask(
            "Rewrite the last question so it makes sense on its own. "
            "Return only the question.\n\n"
            f"Summary: {summary}\n\n"
            f"History:\n{_chat(history)}\n\n"
            f"Question: {question}"
        )

    return {
        "question": question,
        "search_query": question
    }


def retrieve(state: AgentState) -> dict:
    """
    Retrieve relevant document chunks using hybrid search.

    Hybrid search combines semantic and keyword-based retrieval
    through the existing Search class.
    """

    docs = get_search().hybrid_search(
        state["search_query"],
        k=TOP_K
    )

    return {
        "documents": docs
    }


def grade_documents(state: AgentState) -> dict:
    """
    Check whether the retrieved documents can answer the question.

    The LLM returns yes or no to determine whether the retrieved
    context is sufficiently relevant.
    """

    if not state.get("documents"):
        return {
            "relevant": False
        }

    reply = _ask(
        "Can the context answer the question? Reply only yes or no.\n\n"
        f"Question: {state['question']}\n\n"
        f"Context:\n{_context(state)}"
    )

    return {
        "relevant": reply.lower().startswith("yes")
    }


def rewrite_query(state: AgentState) -> dict:
    """
    Rewrite the search query when retrieved documents
    are not sufficiently relevant.

    The rewritten query is used for another retrieval attempt.
    """

    query = _ask(
        "Rewrite this as a better search query for company policy "
        "documents. Keep the meaning. Return only the query.\n\n"
        f"Question: {state['question']}\n"
        f"Previous query: {state['search_query']}"
    )

    return {
        "search_query": query,
        "rewrites": state["rewrites"] + 1
    }


def generate(state: AgentState) -> dict:
    """
    Generate an answer using only the retrieved policy context.

    If the answer is not available in the context, the LLM
    must return the predefined NO_ANSWER response.
    """

    retry = 1 if state.get("answer") else 0

    answer = _ask(
        "Answer using only the context. Cite policy and page. "
        f"If the answer is not there, reply exactly: {NO_ANSWER}\n\n"
        f"Question: {state['question']}\n\n"
        f"Context:\n{_context(state)}"
    )

    return {
        "answer": answer,
        "regenerations": state["regenerations"] + retry
    }


def check_grounding(state: AgentState) -> dict:
    """
    Verify whether the generated answer is supported by the context.

    An answer equal to NO_ANSWER is considered ungrounded.
    This allows the workflow to escalate the question to HR.
    """

    if state["answer"] == NO_ANSWER:
        return {
            "grounded": False
        }

    reply = _ask(
        "Is every claim in the answer supported by the context? "
        "Reply only yes or no.\n\n"
        f"Answer: {state['answer']}\n\n"
        f"Context:\n{_context(state)}"
    )

    return {
        "grounded": reply.lower().startswith("yes")
    }


def fallback(state: AgentState) -> dict:
    """
    Set a safe response when the RAG retry limit is exhausted.

    The graph will subsequently route to the HR email
    drafting ToolNode.
    """

    return {
        "answer": NO_ANSWER,
        "grounded": False
    }


# ============================================================
# HR EMAIL DRAFTING TOOLNODE
# ============================================================


def prepare_draft_tool_call(state: AgentState) -> dict:
    """
    Prepare a tool call for generating an HR email draft.

    This node does not directly execute the drafting function.

    It creates an AIMessage containing a tool call. The actual
    execution is performed by the draft ToolNode in graph.py.
    """

    tool_call_message = _create_tool_call(
        draft_hr_email,
        {
            "question": state["question"],
            "context": _context(state),
        },
    )

    return {
        "tool_messages": [tool_call_message]
    }


def process_draft_tool_result(state: AgentState) -> dict:
    """
    Process the result returned by the drafting ToolNode.

    The ToolNode executes draft_hr_email and stores its
    ToolMessage in the tool_messages state field.

    This node extracts the generated recipient, subject,
    body, and status into the main AgentState.
    """

    result = _read_tool_result(state)

    return {
        "email_to": result.get("to") or "",
        "email_subject": result.get("subject") or "",
        "email_body": result.get("body") or "",
        "email_draft_status": result.get("status", "failed"),
    }


# ============================================================
# HUMAN-IN-THE-LOOP APPROVAL NODE
# ============================================================


def request_email_approval(state: AgentState) -> dict:
    """
    Pause the graph and request user approval before sending email.

    The interrupt displays the generated email draft.

    The graph resumes when the user provides an approval decision.

    Expected resume value:

        {
            "approved": True,
            "subject": "Optional edited subject",
            "body": "Optional edited body"
        }

    The subject and body are optional. If provided, they replace
    the original draft before sending.

    IMPORTANT:
        No email is sent inside this node.
    """

    # This node should only be reached when a valid draft exists.
    if state.get("email_draft_status") != "drafted":
        return {
            "email_approved": False
        }

    # Pause execution and wait for the user's decision.
    # No external side effects occur before this interrupt.
    decision = interrupt(
        {
            "type": "email_approval",
            "message": "Would you like me to send this email to HR?",
            "to": state["email_to"],
            "subject": state["email_subject"],
            "body": state["email_body"],
        }
    )

    # Accept either a dictionary response or a simple boolean.
    if isinstance(decision, dict):

        approved = decision.get("approved", False)

        subject = decision.get(
            "subject",
            state["email_subject"]
        )

        body = decision.get(
            "body",
            state["email_body"]
        )

    else:
        approved = decision is True
        subject = state["email_subject"]
        body = state["email_body"]

    # Only an explicit boolean True is considered approval.
    approved = approved is True

    # Validate any edited email fields.
    if not isinstance(subject, str) or not isinstance(body, str):
        raise ValueError("Email subject and body must be text.")

    subject = subject.strip()
    body = body.strip()

    if approved:
        if not subject or len(subject) > 150:
            raise ValueError("Email subject must contain 1-150 characters.")

        if "\n" in subject or "\r" in subject:
            raise ValueError("Email subject cannot contain line breaks.")

        if not body or len(body) > 5000:
            raise ValueError("Email body must contain 1-5000 characters.")

    return {
        "email_approved": approved,
        "email_subject": subject,
        "email_body": body,
    }


# ============================================================
# HR EMAIL SENDING TOOLNODE
# ============================================================


def prepare_send_tool_call(state: AgentState) -> dict:
    """
    Prepare the Gmail sending tool call after user approval.

    This node does not directly send the email.

    It creates an AIMessage containing a call to send_hr_email.
    The separate sending ToolNode executes that call.

    A defensive approval check prevents accidental execution
    if the graph is incorrectly routed.
    """

    if state.get("email_approved") is not True:
        raise ValueError(
            "Cannot prepare an email sending call without approval."
        )

    tool_call_message = _create_tool_call(
        send_hr_email,
        {
            "to_email": state["email_to"],
            "subject": state["email_subject"],
            "body": state["email_body"],
        },
    )

    return {
        "tool_messages": [tool_call_message]
    }


def process_send_tool_result(state: AgentState) -> dict:
    """
    Process the result returned by the sending ToolNode.

    The ToolNode executes send_hr_email and stores its
    ToolMessage in the tool_messages state field.

    This node extracts the sending status and Gmail details.
    """

    result = _read_tool_result(state)

    return {
        "email_result": result
    }


# ============================================================
# HR ESCALATION RESULT NODE
# ============================================================


def escalation_result(state: AgentState) -> dict:
    """
    Create the final response after the HR escalation process.

    Handles:
        1. Draft generation failure.
        2. User rejection.
        3. Successful email sending.
        4. Gmail sending failure.
    """

    draft_status = state.get("email_draft_status", "")

    if draft_status != "drafted":
        return {
            "answer": (
                f"{NO_ANSWER}\n\n"
                "I could not prepare an HR email draft. "
                "Please contact HR directly."
            )
        }

    if state.get("email_approved") is not True:
        return {
            "answer": (
                f"{NO_ANSWER}\n\n"
                "The HR email was not sent because you did not "
                "approve sending it."
            )
        }

    result = state.get("email_result", {})

    if result.get("status") == "sent":
        return {
            "answer": (
                f"{NO_ANSWER}\n\n"
                "Your HR email was successfully sent."
            )
        }

    return {
        "answer": (
            f"{NO_ANSWER}\n\n"
            "You approved the HR email, but it could not be sent. "
            "Please try again or contact HR directly."
        )
    }


# ============================================================
# CONVERSATION MEMORY NODES
# ============================================================


def remember(state: AgentState) -> dict:
    """
    Append the current question and answer to conversation history.

    This allows the assistant to understand follow-up questions.
    """

    return {
        "messages": [
            HumanMessage(content=state["question"]),
            AIMessage(content=state["answer"]),
        ]
    }


def summarize(state: AgentState) -> dict:
    """
    Summarize older messages when the conversation becomes long.

    Only the most recent KEEP_MESSAGES messages are retained
    in the active conversation history.
    """

    messages = state["messages"]
    summary = state.get("summary", "")

    if len(messages) <= KEEP_MESSAGES:
        return {
            "summary": summary
        }

    old = messages[:-KEEP_MESSAGES]

    summary = _ask(
        "Update the summary with these messages. Keep it short.\n\n"
        f"Summary: {summary}\n\n"
        f"Messages:\n{_chat(old)}"
    )

    return {
        "summary": summary,
        "messages": [
            RemoveMessage(id=m.id)
            for m in old
        ]
    }
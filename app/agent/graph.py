"""LangGraph wiring, routing, HR escalation and SQLite checkpointing.

This module constructs the complete Agentic RAG workflow.

It includes:
1. RAG retrieval and answer generation.
2. Document relevance and answer grounding checks.
3. HR email drafting through a dedicated ToolNode.
4. Human approval using LangGraph interrupt().
5. HR email sending through a separate ToolNode.
6. SQLite checkpointing for conversation persistence.
"""

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from app.agent import nodes
from app.agent.state import AgentState
from app.agent.tools import (
    draft_hr_email,
    send_hr_email,
)
from app.config import (
    MAX_REGENERATIONS,
    MAX_REWRITES,
    RECURSION_LIMIT,
    ROOT,
)


# ============================================================
# TOOLNODE INITIALIZATION
# ============================================================

# The drafting ToolNode can execute only the drafting tool.
# It cannot access the email-sending tool.
draft_tool_node = ToolNode(
    [draft_hr_email],
    messages_key="tool_messages"
)

# The sending ToolNode can execute only the sending tool.
# It is reached only after the approval interrupt returns True.
send_tool_node = ToolNode(
    [send_hr_email],
    messages_key="tool_messages"
)


# ============================================================
# ROUTING FUNCTIONS
# ============================================================


def route_guardrail(state: AgentState) -> str:
    """
    Decide whether the question can proceed to the RAG workflow.

    If the guardrail has already generated a response, stop.
    Otherwise, continue with contextualization.
    """

    return END if state.get("answer") else "contextualize"


def route_grade(state: AgentState) -> str:
    """
    Decide what happens after document relevance grading.

    Relevant documents:
        Proceed to answer generation.

    Irrelevant documents:
        Rewrite the query while retries remain.

    Retries exhausted:
        Move to the fallback node.
    """

    if state["relevant"]:
        return "generate"

    if state["rewrites"] < MAX_REWRITES:
        return "rewrite_query"

    return "fallback"


def route_grounding(state: AgentState) -> str:
    """
    Decide what happens after checking answer grounding.

    Grounded answer:
        Save it to conversation memory.

    Ungrounded answer:
        Regenerate it while retries remain.

    Retries exhausted:
        Move to fallback and begin HR escalation.
    """

    if state.get("grounded"):
        return "remember"

    if state["regenerations"] < MAX_REGENERATIONS:
        return "generate"

    return "fallback"


def route_draft(state: AgentState) -> str:
    """
    Check whether the HR email draft was generated successfully.

    Successful draft:
        Proceed to the approval interrupt.

    Failed draft:
        Move to the final escalation response.
    """

    if state.get("email_draft_status") == "drafted":
        return "request_email_approval"

    return "escalation_result"


def route_approval(state: AgentState) -> str:
    """
    Route according to the user's email approval decision.

    Approved:
        Prepare the sending tool call.

    Rejected:
        Skip sending and create the final response.
    """

    if state.get("email_approved") is True:
        return "prepare_send_tool_call"

    return "escalation_result"


# ============================================================
# GRAPH CONSTRUCTION
# ============================================================


def build_graph():
    """
    Construct and compile the complete agentic RAG workflow.

    The graph contains:
        1. Existing RAG nodes.
        2. Separate drafting and sending ToolNodes.
        3. Human approval through interrupt().
        4. Conversation memory nodes.
        5. SQLite checkpointing.

    Returns:
        Compiled LangGraph application.
    """

    # Create the state graph.
    graph = StateGraph(AgentState)

    # --------------------------------------------------------
    # REGISTER RAG NODES
    # --------------------------------------------------------

    graph.add_node("guardrail", nodes.guardrail)
    graph.add_node("contextualize", nodes.contextualize)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade_documents", nodes.grade_documents)
    graph.add_node("rewrite_query", nodes.rewrite_query)
    graph.add_node("generate", nodes.generate)
    graph.add_node("check_grounding", nodes.check_grounding)
    graph.add_node("fallback", nodes.fallback)

    # --------------------------------------------------------
    # REGISTER DRAFTING TOOL WORKFLOW
    # --------------------------------------------------------

    # Prepares an AIMessage containing the drafting tool call.
    graph.add_node(
        "prepare_draft_tool_call",
        nodes.prepare_draft_tool_call
    )

    # Actual execution of draft_hr_email().
    graph.add_node(
        "draft_tool_node",
        draft_tool_node
    )

    # Extracts the result returned by the drafting ToolNode.
    graph.add_node(
        "process_draft_tool_result",
        nodes.process_draft_tool_result
    )

    # --------------------------------------------------------
    # REGISTER HUMAN APPROVAL NODE
    # --------------------------------------------------------

    graph.add_node(
        "request_email_approval",
        nodes.request_email_approval
    )

    # --------------------------------------------------------
    # REGISTER SENDING TOOL WORKFLOW
    # --------------------------------------------------------

    # Prepares the sending tool call after approval.
    graph.add_node(
        "prepare_send_tool_call",
        nodes.prepare_send_tool_call
    )

    # Actual execution of send_hr_email().
    graph.add_node(
        "send_tool_node",
        send_tool_node
    )

    # Extracts the result returned by the sending ToolNode.
    graph.add_node(
        "process_send_tool_result",
        nodes.process_send_tool_result
    )

    # Final escalation response.
    graph.add_node(
        "escalation_result",
        nodes.escalation_result
    )

    # --------------------------------------------------------
    # REGISTER CONVERSATION MEMORY NODES
    # --------------------------------------------------------

    graph.add_node("remember", nodes.remember)
    graph.add_node("summarize", nodes.summarize)

    # ========================================================
    # RAG WORKFLOW
    # ========================================================

    graph.add_edge(START, "guardrail")

    graph.add_conditional_edges(
        "guardrail",
        route_guardrail,
        [
            "contextualize",
            END
        ]
    )

    graph.add_edge("contextualize", "retrieve")
    graph.add_edge("retrieve", "grade_documents")

    graph.add_conditional_edges(
        "grade_documents",
        route_grade,
        [
            "generate",
            "rewrite_query",
            "fallback"
        ]
    )

    graph.add_edge("rewrite_query", "retrieve")

    graph.add_edge("generate", "check_grounding")

    graph.add_conditional_edges(
        "check_grounding",
        route_grounding,
        [
            "remember",
            "generate",
            "fallback"
        ]
    )

    # ========================================================
    # HR EMAIL DRAFTING WORKFLOW
    # ========================================================

    # RAG failure starts the email drafting process.
    graph.add_edge(
        "fallback",
        "prepare_draft_tool_call"
    )

    # The drafting preparation node creates the tool call.
    graph.add_edge(
        "prepare_draft_tool_call",
        "draft_tool_node"
    )

    # ToolNode executes draft_hr_email().
    graph.add_edge(
        "draft_tool_node",
        "process_draft_tool_result"
    )

    # Check whether the draft was generated successfully.
    graph.add_conditional_edges(
        "process_draft_tool_result",
        route_draft,
        [
            "request_email_approval",
            "escalation_result"
        ]
    )

    # ========================================================
    # HUMAN APPROVAL WORKFLOW
    # ========================================================

    # This node pauses execution using interrupt().
    graph.add_conditional_edges(
        "request_email_approval",
        route_approval,
        [
            "prepare_send_tool_call",
            "escalation_result"
        ]
    )

    # ========================================================
    # HR EMAIL SENDING WORKFLOW
    # ========================================================

    # Only the approved route reaches this preparation node.
    graph.add_edge(
        "prepare_send_tool_call",
        "send_tool_node"
    )

    # ToolNode executes send_hr_email().
    graph.add_edge(
        "send_tool_node",
        "process_send_tool_result"
    )

    # Process the Gmail result.
    graph.add_edge(
        "process_send_tool_result",
        "escalation_result"
    )

    # ========================================================
    # CONVERSATION MEMORY
    # ========================================================

    graph.add_edge(
        "escalation_result",
        "remember"
    )

    graph.add_edge(
        "remember",
        "summarize"
    )

    graph.add_edge(
        "summarize",
        END
    )

    # ========================================================
    # SQLITE CHECKPOINTING
    # ========================================================

    # Store conversation checkpoints in the project root.
    connection = sqlite3.connect(
        ROOT / "checkpoints.sqlite",
        check_same_thread=False
    )

    checkpointer = SqliteSaver(connection)

    # Compile the graph with persistent checkpointing.
    return graph.compile(
        checkpointer=checkpointer
    )


# Build the compiled graph once.
agent = build_graph()


# ============================================================
# GRAPH INVOCATION HELPERS
# ============================================================


def _get_config(thread_id: str) -> dict:
    """
    Create the configuration used to identify a conversation.

    The thread ID allows LangGraph to resume the correct
    conversation checkpoint after an approval interrupt.
    """

    return {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": RECURSION_LIMIT,
    }


def invoke_agent(
    question: str,
    thread_id: str = "default"
) -> dict:
    """
    Start a new user question in the graph.

    Returns the complete graph result.

    If the graph pauses for HR email approval, the result
    contains the __interrupt__ field.
    """

    return agent.invoke(
        {
            "question": question
        },
        config=_get_config(thread_id)
    )


def resume_agent(
    decision: dict,
    thread_id: str = "default"
) -> dict:
    """
    Resume a paused graph after the user makes an approval decision.

    Args:
        decision:
            Dictionary containing the user's decision.

            Approval:
                {"approved": True}

            Rejection:
                {"approved": False}

            Optional edited subject and body may also be supplied.

        thread_id:
            The same thread ID used when the graph was started.

    Returns:
        dict: Result after the graph resumes and completes.
    """

    return agent.invoke(
        Command(resume=decision),
        config=_get_config(thread_id)
    )


def ask(
    question: str,
    thread_id: str = "default"
):
    """
    Convenience function for a normal, non-interactive question.

    For applications that need to handle HR approval, use
    invoke_agent() and resume_agent() instead.

    Returns:
        str: Final answer when the graph completes normally.
        dict: Complete result if the graph pauses for approval.
    """

    result = invoke_agent(
        question=question,
        thread_id=thread_id
    )

    # An interrupt means the frontend must ask for approval.
    if result.get("__interrupt__"):
        return result

    return result["answer"]
"""Processes user queries through the Agentic RAG graph."""

from app.agent.graph import invoke_agent, resume_agent


class QueryProcessor:
    """
    Handles user queries and HR email approval through the graph.
    """

    def process_query(
        self,
        query: str,
        thread_id: str,
    ) -> dict:
        """
        Process a new user question.

        Returns either:
            - A completed answer.
            - An HR email draft requiring user approval.
        """

        if not query or not query.strip():
            raise ValueError("Please enter a valid question.")

        print("\n[DEBUG] Before invoking the graph")

        result = invoke_agent(
            question=query,
            thread_id=thread_id
        )

        print("\n[DEBUG] Graph execution completed or paused")

        # Check whether LangGraph is waiting for approval.
        if result.get("__interrupt__"):

            interrupt_data = result["__interrupt__"][0].value

            return {
                "status": "approval_required",
                "email_draft": interrupt_data
            }

        return {
            "status": "completed",
            "answer": result["answer"]
        }

    def approve_email(
        self,
        thread_id: str,
        approved: bool,
        subject: str = None,
        body: str = None,
    ) -> dict:
        """
        Resume the graph after the user approves or rejects
        the HR email draft.

        Optional subject and body allow the user to edit
        the draft before sending.
        """

        decision = {
            "approved": approved
        }

        if subject is not None:
            decision["subject"] = subject

        if body is not None:
            decision["body"] = body

        result = resume_agent(
            decision=decision,
            thread_id=thread_id
        )

        if result.get("__interrupt__"):
            return {
                "status": "approval_required",
                "email_draft": result["__interrupt__"][0].value
            }

        return {
            "status": "completed",
            "answer": result["answer"]
        }
"""Command-line interface for the Agentic RAG Company Policy Assistant."""

from app.query import QueryProcessor


def display_answer(result: dict) -> None:
    """Display the completed answer returned by the graph."""

    print("\n========== ANSWER ==========")
    print(result.get("answer", "No answer was generated."))


def display_email_draft(draft: dict) -> None:
    """Display the HR email draft and its details."""

    print("\n========== HR EMAIL DRAFT ==========")
    print(f"To      : {draft.get('to', 'Not specified')}")
    print(f"Subject : {draft.get('subject', 'Not specified')}")
    print("\nBody:")
    print(draft.get("body", "No email body available."))


def main():
    """Run the interactive command-line application."""

    processor = QueryProcessor()

    # Maintain the same thread ID throughout this conversation.
    thread_id = "conversation_1"

    while True:

        question = input(
            "\nEnter your question (type exit to quit): "
        ).strip()

        if question.lower() == "exit":
            print("\nExiting the application.")
            break

        try:
            # Process the user's question through LangGraph.
            result = processor.process_query(
                query=question,
                thread_id=thread_id
            )

            # Handle a normal completed response.
            if result["status"] == "completed":
                display_answer(result)

            # Handle an HR email approval interrupt.
            elif result["status"] == "approval_required":

                draft = result["email_draft"]

                display_email_draft(draft)

                # Explicitly ask the user for approval.
                decision = input(
                    "\nWould you like me to send this email? (yes/no): "
                ).strip().lower()

                approved = decision in ("yes", "y")

                # Resume the paused graph with the user's decision.
                final_result = processor.approve_email(
                    thread_id=thread_id,
                    approved=approved
                )

                display_answer(final_result)

            else:
                print("\nUnexpected response:", result)

        except Exception as error:
            print(f"\nAn error occurred: {error}")


if __name__ == "__main__":
    main()
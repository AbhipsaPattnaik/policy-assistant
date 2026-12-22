from app.search import Search


class QueryProcessor:
    """
    Handles user queries and retrieves relevant
    policy document chunks using hybrid search.
    """

    def __init__(self):
        self.searcher = Search()

    def process_query(self, query: str, k: int = 4):

        if not query or not query.strip():
            raise ValueError("Please enter a valid question.")

        results = self.searcher.hybrid_search(
        query=query,
        k=k
        )

        formatted_results = []

        for rank, document in enumerate(results, start=1):

            score = document.metadata.get("rrf_score", 0)

            formatted_results.append(
            f"""
    Document {rank}
    Policy: {document.metadata.get('policy', 'N/A')}
    Page: {document.metadata.get('page', 'N/A')}

    Content:
    {document.page_content}

    RRF Score: {score:.6f}
"""
        )

        return "\n".join(formatted_results)
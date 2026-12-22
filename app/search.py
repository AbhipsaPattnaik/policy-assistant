import re

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from app.retrieval import Retrieval


class Search:

    def __init__(self):
        self.retriever = Retrieval()
        self.bm25 = None
        self.documents = []

    def load_documents(self):
        """
        Load all chunks and metadata from ChromaDB
        for building the BM25 index.
        """

        collection = self.retriever.vector_store

        data = collection.get(
            include=["documents", "metadatas"]
        )

        self.documents = [
            Document(
                page_content=content,
                metadata=metadata
            )
            for content, metadata in zip(
                data["documents"],
                data["metadatas"]
            )
        ]

        return self.documents

    def tokenize(self, text: str):
        """
        Convert text into lowercase alphanumeric tokens.
        """

        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    def load_bm25(self):
        """
        Build the BM25 keyword search index.
        """

        if not self.documents:
            self.load_documents()

        tokenized_documents = [
            self.tokenize(doc.page_content)
            for doc in self.documents
        ]

        if not tokenized_documents:
            raise ValueError("No documents available for BM25.")

        self.bm25 = BM25Okapi(tokenized_documents)

        return self.bm25

    def keyword_search(self, query: str, k: int = 10):
        """
        Retrieve chunks using BM25 keyword matching.
        """

        if self.bm25 is None:
            self.load_bm25()

        tokenized_query = self.tokenize(query)

        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranked_indices:

            if scores[index] <= 0:
                continue

            results.append(
                (self.documents[index], float(scores[index]))
            )

            if len(results) == k:
                break

        return results

    def hybrid_search(
        self,
        query: str,
        k: int = 4,
        rrf_constant: int = 60
    ):
        """
        Hybrid search using semantic search,
        BM25 and Reciprocal Rank Fusion.
        """

        # STEP 1: Semantic search

        semantic_results = (
            self.retriever.vector_store.similarity_search(
                query=query,
                k=10
            )
        )

        # STEP 2: BM25 search

        keyword_results = self.keyword_search(
            query=query,
            k=10
        )

        print("\n========== SEMANTIC SEARCH ==========")

        for rank, doc in enumerate(semantic_results, start=1):

            print(f"\nRank: {rank}")
            print("Policy:", doc.metadata.get("policy"))
            print("Page:", doc.metadata.get("page"))
            print("Start index:", doc.metadata.get("start_index"))
            print("Content:", doc.page_content[:120])

        print("\n========== BM25 SEARCH ==========")

        for rank, (doc, bm25_score) in enumerate(
            keyword_results, start=1
        ):

            print(f"\nRank: {rank}")
            print("Policy:", doc.metadata.get("policy"))
            print("Page:", doc.metadata.get("page"))
            print("Start index:", doc.metadata.get("start_index"))
            print("BM25 score:", bm25_score)
            print("Content:", doc.page_content[:120])

        # STEP 3: Initialize RRF dictionaries

        rrf_scores = {}
        document_lookup = {}

        # STEP 4: Semantic RRF contributions

        print("\n========== SEMANTIC RRF CONTRIBUTIONS ==========")

        for rank, doc in enumerate(semantic_results, start=1):

            key = (
                doc.metadata["source"],
                doc.metadata["pdf_page"],
                doc.metadata["start_index"],
                doc.page_content
            )

            contribution = 1 / (rrf_constant + rank)

            rrf_scores[key] = (
                rrf_scores.get(key, 0) + contribution
            )

            document_lookup[key] = doc

            print(
                f"Rank: {rank} | "
                f"Contribution: {contribution:.8f}"
            )

        # STEP 5: BM25 RRF contributions

        print("\n========== BM25 RRF CONTRIBUTIONS ==========")

        for rank, (doc, bm25_score) in enumerate(
            keyword_results, start=1
        ):

            key = (
                doc.metadata["source"],
                doc.metadata["pdf_page"],
                doc.metadata["start_index"],
                doc.page_content
            )

            contribution = 1 / (rrf_constant + rank)

            rrf_scores[key] = (
                rrf_scores.get(key, 0) + contribution
            )

            document_lookup[key] = doc

            print(
                f"Rank: {rank} | "
                f"Contribution: {contribution:.8f}"
            )

        # STEP 6: Print combined RRF scores

        print("\n========== FINAL RRF SCORES ==========")

        for key, score in rrf_scores.items():

            print("\nPage:", key[1])
            print("Start index:", key[2])
            print("RRF score:", f"{score:.8f}")

        # STEP 7: Sort by RRF score

        ranked_results = sorted(
            rrf_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        # STEP 8: Return top k documents

        final_results = []

        for key, score in ranked_results[:k]:

            doc = document_lookup[key]

            doc.metadata["rrf_score"] = float(score)

            final_results.append(doc)

        return final_results
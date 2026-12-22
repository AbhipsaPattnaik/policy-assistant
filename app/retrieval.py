from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from app.config import (
    EMBEDDING_MODEL,
    CHROMA_DIR,
    COLLECTION,
    TOP_K
)


class Retrieval:
    """
    Handles retrieval of relevant policy documents
    from the ChromaDB vector database using cosine similarity.
    """

    def __init__(self):
        """Initialize model and vector store attributes."""

        self.embedding_model = None
        self.vector_store = None

        self.load_model()
        self.load_vector_store()

    def load_model(self):
        """
        Load the Hugging Face embedding model.

        Returns:
            HuggingFaceEmbeddings: Loaded embedding model.
        """

        self.embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

        return self.embedding_model

    def load_vector_store(self):
        """
        Load the existing persistent ChromaDB collection.

        Returns:
            Chroma: Loaded vector store.
        """

        if self.embedding_model is None:
            self.load_model()

        self.vector_store = Chroma(
            collection_name=COLLECTION,
            persist_directory=str(CHROMA_DIR),
            embedding_function=self.embedding_model
        )

        return self.vector_store

    def retrieve(self, query: str):
        """
        Retrieve the most relevant policy chunks
        using cosine-based similarity search.

        Args:
            query (str): User's policy-related question.

        Returns:
            list: Retrieved documents with relevance scores.
        """

        if self.vector_store is None:
            self.load_vector_store()

        results = self.vector_store.similarity_search_with_relevance_scores(
            query=query,
            k=TOP_K
        )

        return results
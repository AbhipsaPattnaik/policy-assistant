from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from app.config import (
    EMBEDDING_MODEL,
    CHROMA_DIR,
    COLLECTION
)


class Embedding:
    """
    Handles loading the embedding model and storing
    document embeddings in the ChromaDB vector database.
    """

    def __init__(self):
        """Initialize the embedding model attribute."""
        print(f"\n[DEBUG] Constructor called\n")
        self.embedding_model = None

    def load_model(self):
        """
        Load the configured Hugging Face embedding model.

        Returns:
            HuggingFaceEmbeddings: Initialized embedding model.
        """

        self.embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )
        print(f"\n[DEBUG] EMBEDDING MODEL LOADED\n ")
        return self.embedding_model

    def embed_and_store(self, chunks):
        """
        Generate embeddings for document chunks and
        store them in the persistent ChromaDB collection.

        Args:
            chunks (list[Document]): Document chunks to embed.

        Returns:
            Chroma: Initialized ChromaDB vector store.
        """

        if self.embedding_model is None:
            self.load_model()

        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding_model,
            collection_name=COLLECTION,
            persist_directory=str(CHROMA_DIR),
            collection_metadata={"hnsw:space": "cosine"}
        )

        return vector_store
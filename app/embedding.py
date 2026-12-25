from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from app.config import (
    EMBEDDING_MODEL,
    CHROMA_DIR,
    COLLECTION
)


class Embedding:

    def __init__(self):
        self.embedding_model = None
        self.vector_store = None

    def load_model(self):

        self.embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL
        )

        return self.embedding_model

    def embed_and_store(self, chunks):

        if self.embedding_model is None:
            self.load_model()

        # Connect to the existing collection
        existing_store = Chroma(
            collection_name=COLLECTION,
            persist_directory=str(CHROMA_DIR),
            embedding_function=self.embedding_model
        )

        # Remove the old collection before rebuilding
        existing_store.delete_collection()

        # Create a new collection with the latest chunks
        self.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embedding_model,
            collection_name=COLLECTION,
            persist_directory=str(CHROMA_DIR),
            collection_metadata={"hnsw:space": "cosine"}
        )

        print(
            f"Successfully stored {len(chunks)} chunks in ChromaDB."
        )

        return self.vector_store
from app.ingest import run
from app.chunking import Chunking
from app.embedding import Embedding


def main():

    print("\n========== PDF INGESTION ==========")

    # Step 1: Read and preprocess PDF
    records = run()

    print("\n========== CHUNKING ==========")

    # Step 2: Convert processed records into chunks
    chunker = Chunking()
    chunks = chunker.split_documents(records)

    print(f"Total chunks created: {len(chunks)}")

    print("\n========== EMBEDDING ==========")

    # Step 3: Generate embeddings and store in ChromaDB
    embedder = Embedding()
    embedder.load_model()
    embedder.embed_and_store(chunks)

    print("\nIndex rebuilt successfully!")


if __name__ == "__main__":
    main()
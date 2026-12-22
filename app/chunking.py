from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class Chunking:
    """
    Handles splitting preprocessed PDF documents into smaller text chunks.
    """

    def __init__(self, chunk_size:int=800, chunk_overlap:int=150):
        """
        Initialize the recursive character text splitter.

        Args:
            chunk_size (int): Maximum number of characters in a chunk.
            chunk_overlap (int): Number of overlapping characters
                between consecutive chunks.
        """

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True
        )

    def split_documents(self, records):
        """
        Convert preprocessed PDF records into LangChain Documents
        and split them into smaller chunks.

        Args:
            records (list[dict]): Preprocessed PDF page records containing
                text and document metadata.

        Returns:
            list[Document]: List of text chunks with their metadata.
        """

        documents = []

        for record in records:
            doc = Document(
                page_content=record["text"],
                metadata={
                    "title": record["title"],
                    "source": record["source"],
                    "policy": record["policy"],
                    "page": record["page"],
                    "pdf_page": record["pdf_page"]
                }
            )

            documents.append(doc)
        print(f"[DEBUG] Chunking is going to start\n")
        chunks = self.text_splitter.split_documents(documents)

        print(f"\n[DEBUG] Chunking Operation Completed: {len(records)} split to {len(documents)} chunks\n")

        return chunks
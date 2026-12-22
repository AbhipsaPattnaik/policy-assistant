Titan Company Policy Assistant

An AI-powered Company Policy Assistant designed to help users retrieve and understand information from company policies using Retrieval-Augmented Generation (RAG).

The project uses a hybrid retrieval approach combining semantic search and keyword-based search to identify relevant information from company policy documents.

Project Overview

Understanding lengthy company policy documents can be time-consuming. This project aims to simplify policy information retrieval by allowing users to ask questions in natural language and retrieve relevant policy sections.

The system is being developed towards an Agentic RAG architecture with query classification, retrieval evaluation, query rewriting and response generation.

Tech Stack

- Programming Language: Python
- LLM Integration: Groq (planned)
- Embeddings: Hugging Face Sentence Transformers
- Vector Database: ChromaDB
- Semantic Search: Vector Similarity Search
- Keyword Search: BM25
- Hybrid Retrieval: Reciprocal Rank Fusion (RRF)
- Orchestration: LangGraph (planned)
- Backend: FastAPI (planned)
- Frontend: Streamlit (planned)
- Evaluation & Observability: LangSmith (planned)

Current Features

- PDF document ingestion and preprocessing.
- Removal of repeated headers, footers and unnecessary whitespace.
- Policy-wise document organization and metadata extraction.
- Recursive character text splitting with overlapping chunks.
- Text embeddings using "all-MiniLM-L6-v2".
- Persistent vector storage using ChromaDB.
- Semantic retrieval using cosine similarity.
- Keyword-based retrieval using BM25.
- Hybrid search using Reciprocal Rank Fusion (RRF).
- Retrieval of relevant policy sections with source metadata.

Project Architecture

PDF Documents
     |
     v
PDF Ingestion & Preprocessing
     |
     v
Document Chunking
     |
     v
Text Embeddings
     |
     v
ChromaDB Vector Store
     |
     v
User Query
     |
     +------------------+
     |                  |
     v                  v
Semantic Search      BM25 Search
     |                  |
     +--------+---------+
              |
              v
     Reciprocal Rank Fusion
              |
              v
     Ranked Relevant Chunks
              |
              v
        Retrieved Context

Project Structure

policy-assistant/
|
|-- app/
|   |-- config.py
|   |-- ingest.py
|   |-- chunking.py
|   |-- embedding.py
|   |-- retrieval.py
|   |-- search.py
|   |-- query.py
|   |-- main.py
|
|-- scripts/
|   |-- rebuild_index.py
|
|-- data/
|   |-- pdf/
|   |-- processed/
|
|-- chroma_db/
|-- evals/
|-- ui/
|
|-- .env
|-- .gitignore
|-- pyproject.toml
|-- requirements.txt
|-- README.md

Setup and Installation

1. Clone the repository:

git clone https://github.com/AbhipsaPatnaik/policy-assistant.git

2. Navigate to the project directory:

cd policy-assistant

3. Install dependencies using "uv":

uv sync

4. Add the required policy PDF and its corresponding JSON configuration file to "data/pdf/".

5. Configure environment variables in a ".env" file when required by the LLM integration.

Running the Project

Build or rebuild the vector database:

uv run python -m scripts.rebuild_index

Run the application:

uv run python -m app.main

Planned Enhancements

- LLM-based grounded response generation.
- Query classification and routing.
- Guardrails for inappropriate and out-of-scope queries.
- Retrieval relevance grading.
- Query rewriting and bounded retrieval retries.
- Agentic workflow orchestration using LangGraph.
- Human-in-the-loop HR escalation.
- FastAPI backend and Streamlit frontend integration.
- Evaluation datasets, tracing and observability using LangSmith.

Future Vision

The goal is to develop a reliable Agentic RAG-based assistant that can understand company policy queries, retrieve relevant policy information, evaluate retrieval quality and generate accurate, context-grounded responses.

---

Note: The original policy PDF and generated vector database are excluded from this public repository. Users must provide the required source document before rebuilding the index.
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Paths (the project root is the folder that contains app/)
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CHROMA_DIR = ROOT / "chroma_db"

# Embeddings and vector store
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION = "policies"
TOP_K = 4

# LLM
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# Agent limits (these stop the retry loops)
MAX_REWRITES = 2
MAX_REGENERATIONS = 2
RECURSION_LIMIT = 25

# Guardrails
MAX_QUESTION_LEN = 500

print(f"\n[DEBUG] CONFIG OPERATION COMPLETED\n")
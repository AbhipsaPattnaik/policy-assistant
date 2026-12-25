"""Groq chat model used by the graph nodes and helper functions."""

import os
from functools import lru_cache

from langchain_groq import ChatGroq

from app.config import GROQ_MODEL


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    """
    Create the Groq chat model once and reuse it.

    The model is shared by the RAG nodes and the HR email
    drafting helper.

    Temperature is set to zero to make responses more consistent.

    Returns:
        ChatGroq: Configured Groq chat model.

    Raises:
        ValueError: If GROQ_API_KEY is not configured.
    """

    # Check whether the Groq API key is available.
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to your .env file."
        )

    # Initialize and return the model.
    return ChatGroq(
        model=GROQ_MODEL,
        temperature=0,
        max_retries=2
    )
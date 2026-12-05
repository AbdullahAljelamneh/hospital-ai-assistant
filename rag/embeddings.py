"""Shared embedding code for ingest and retrieval.

e5 models need a prefix: "passage: " for documents and "query: " for questions.
Chroma's built-in SentenceTransformer helper does not add prefixes, so we embed here
and hand the vectors to Chroma ourselves. Ingest and retrieval MUST use the same model.
"""

import sys
from pathlib import Path
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import (
    EMBEDDING_MODEL,
    EMBEDDING_PASSAGE_PREFIX,
    EMBEDDING_QUERY_PREFIX,
)


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Embed document chunks (used at ingest time)."""
    vectors = _model().encode(
        [EMBEDDING_PASSAGE_PREFIX + t for t in texts],
        normalize_embeddings=True,
        batch_size=16,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    """Embed one caller question (used at retrieval time)."""
    vector = _model().encode(
        [EMBEDDING_QUERY_PREFIX + text], normalize_embeddings=True
    )[0]
    return vector.tolist()

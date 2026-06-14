"""Embeddings + Chroma vector store helpers.

Both the ingestion pipeline and the query pipeline need the *same* embedding
model and the *same* Chroma collection, so they live here in one place.

Why these choices (interview notes):
  * Embeddings: `all-MiniLM-L6-v2` — small (~80 MB), fast, runs on CPU, free.
    We normalize embeddings so cosine similarity behaves well.
  * Vector DB: ChromaDB — trivial local persistence + rich metadata filtering,
    which we rely on for per-paper source attribution and idempotent re-ingest.
"""

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from .config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the sentence-transformer embedding model once and cache it."""
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore() -> Chroma:
    """Return the persistent Chroma collection (created on first use)."""
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.vectorstore_path),
    )


def delete_paper(arxiv_id: str) -> int:
    """Delete every chunk belonging to a paper. Makes re-ingestion idempotent.

    Returns the number of chunks deleted.
    """
    store = get_vectorstore()
    existing = store._collection.get(where={"arxiv_id": arxiv_id})  # noqa: SLF001
    ids = existing.get("ids", [])
    if ids:
        store._collection.delete(where={"arxiv_id": arxiv_id})  # noqa: SLF001
    return len(ids)


def list_papers() -> list[dict]:
    """Return one summary row per ingested paper: {arxiv_id, title, chunks}."""
    store = get_vectorstore()
    data = store._collection.get(include=["metadatas"])  # noqa: SLF001
    papers: dict[str, dict] = {}
    for md in data.get("metadatas", []) or []:
        aid = md.get("arxiv_id", "unknown")
        if aid not in papers:
            papers[aid] = {
                "arxiv_id": aid,
                "title": md.get("title", "(unknown title)"),
                "source": md.get("source"),
                "chunks": 0,
            }
        papers[aid]["chunks"] += 1
    return sorted(papers.values(), key=lambda p: p["arxiv_id"])

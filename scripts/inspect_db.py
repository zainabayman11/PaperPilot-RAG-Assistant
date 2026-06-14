"""Inspect the vector store — see exactly what's inside ChromaDB.

Usage (from the project root):
    python -m scripts.inspect_db                 # overview: collections + papers
    python -m scripts.inspect_db 2506.02153      # peek at a paper's first chunks
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chromadb  # noqa: E402

from src.config import settings  # noqa: E402
from src.vectorstore import list_papers  # noqa: E402


def overview() -> None:
    client = chromadb.PersistentClient(path=str(settings.vectorstore_path))
    print(f"Vector store path: {settings.vectorstore_path}\n")

    print("=" * 70)
    print("COLLECTIONS (each engine has its own)")
    print("=" * 70)
    for col in client.list_collections():
        count = client.get_collection(col.name).count()
        print(f"  {col.name:25} -> {count:>5} vectors")

    print("\n" + "=" * 70)
    print(f"PAPERS in '{settings.collection_name}' (the LangChain basic index)")
    print("=" * 70)
    papers = list_papers()
    for p in papers:
        print(f"  [{p['arxiv_id']:55}] {p['chunks']:>4} chunks")
    print(f"\n  Total: {len(papers)} papers, "
          f"{sum(p['chunks'] for p in papers)} chunks")
    print("\nTip: peek inside a paper ->  python -m scripts.inspect_db <arxiv_id>")


def peek(arxiv_id: str, n: int = 3) -> None:
    client = chromadb.PersistentClient(path=str(settings.vectorstore_path))
    col = client.get_collection(settings.collection_name)
    data = col.get(
        where={"arxiv_id": arxiv_id},
        include=["documents", "metadatas"],
        limit=n,
    )
    ids = data.get("ids", [])
    if not ids:
        print(f"No chunks found for arxiv_id='{arxiv_id}'.")
        print("Run `python -m scripts.inspect_db` to see valid ids.")
        return

    print("=" * 70)
    print(f"First {len(ids)} chunks of '{arxiv_id}'")
    print("=" * 70)
    for doc, md in zip(data["documents"], data["metadatas"]):
        print(f"\n--- chunk_id={md.get('chunk_id')} | page={md.get('page')} ---")
        print(f"    source: {md.get('source')}")
        print(f"    text  : {doc[:400].strip()}...")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        peek(sys.argv[1])
    else:
        overview()

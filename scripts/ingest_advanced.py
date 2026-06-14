"""Re-ingest a folder of papers into the ADVANCED parent-child index.

This builds the index used by the advanced retriever (parent-child chunking +
cross-encoder re-ranking) — separate from the basic index, so you can compare.

Usage (from the project root):
    python -m scripts.ingest_advanced "D:/Orange_Training/Papers"
    python -m scripts.ingest_advanced                 # defaults to data/papers
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import advanced_rag  # noqa: E402
from src.ingest import SUPPORTED_EXTENSIONS  # noqa: E402


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/papers")
    files = sorted(
        p for p in folder.glob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    print(f">> Advanced (parent-child) ingestion from: {folder}  ({len(files)} files)")
    print(">> Resetting the advanced index first...\n")
    advanced_rag.reset_index()

    for f in files:
        r = advanced_rag.ingest_file(f)
        print(f"   [{r['arxiv_id']:55}] {r['pages']:>3} pages | {r['source']}")

    print("\nDone. Children embedded + parents stored in the advanced index.")


if __name__ == "__main__":
    main()

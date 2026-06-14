"""Ingest a whole folder of local PDFs into PaperPilot.

Point it at any folder of papers you've already downloaded — no arXiv needed.

Usage (from the project root):
    python -m scripts.ingest_folder "D:/Orange_Training/Papers"
    python -m scripts.ingest_folder                # defaults to data/papers
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest import ingest_directory  # noqa: E402


def main() -> None:
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/papers"
    print(f">> Ingesting PDFs from: {folder}\n")
    total_chunks = 0
    for r in ingest_directory(folder):
        total_chunks += r["chunks"]
        print(f"   [{r['arxiv_id']}] {r['chunks']:>4} chunks | {r['source']}")
    print(f"\nDone. {total_chunks} chunks indexed.")


if __name__ == "__main__":
    main()

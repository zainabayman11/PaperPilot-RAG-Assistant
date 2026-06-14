"""Build the paper-summary index (one LLM summary per ingested paper).

Run once after ingesting papers:
    python -m scripts.build_summaries

Needs a Groq key (it calls the LLM once per paper).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.summaries import build_summaries  # noqa: E402


def main() -> None:
    print(">> Building paper-summary index (one LLM summary per paper)...\n")
    summaries = build_summaries()
    print(f"\nDone. {len(summaries)} summaries built -> data/paper_summaries.json")


if __name__ == "__main__":
    main()

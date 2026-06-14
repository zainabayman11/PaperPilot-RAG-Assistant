"""End-to-end demo with no server required.

Ingests two classic papers, then asks a few questions and prints grounded
answers with their sources. Great for a quick live demo in an interview.

Run from the project root:  python -m scripts.demo
"""

import sys
from pathlib import Path

# Make `src` importable when run as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingest import ingest_arxiv  # noqa: E402
from src.rag_chain import answer_question  # noqa: E402

PAPERS = [
    "1706.03762",  # Attention Is All You Need (Transformer)
    "2005.11401",  # Retrieval-Augmented Generation (RAG)
]

QUESTIONS = [
    "What problem does the attention mechanism solve in the Transformer?",
    "What does Retrieval-Augmented Generation combine to answer questions?",
    "How do the two papers differ in how they use external information?",
    "What is the capital of France?",  # <- should be refused (grounding guardrail)
]


def main() -> None:
    print(">> Ingesting papers...\n")
    for paper in PAPERS:
        out = ingest_arxiv(paper)
        print(f"   [{out['arxiv_id']}] {out['chunks']} chunks | {out['title']}")

    print("\n>> Asking questions...\n")
    for q in QUESTIONS:
        result = answer_question(q)
        print("-" * 70)
        print(f"Q: {q}")
        print(f"A: {result['answer']}")
        srcs = ", ".join(
            sorted({s["arxiv_id"] for s in result["sources"] if s["arxiv_id"]})
        )
        print(f"Sources: {srcs or '(none)'}  |  chunks used: {result['retrieved_chunks']}")
    print("-" * 70)


if __name__ == "__main__":
    main()

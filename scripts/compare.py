"""Side-by-side comparison: ask the SAME question to the LangChain and the
LlamaIndex pipelines over the SAME papers.

This is a strong interview artifact: it proves you implemented RAG in *both*
frameworks and can reason about the differences.

Usage (from the project root):
    python -m scripts.compare "D:/Orange_Training/Papers" "What are small language models?"
    python -m scripts.compare                       # uses data/papers + a default question
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import ingest as lc_ingest  # noqa: E402
from src import llamaindex_pipeline as li  # noqa: E402
from src.rag_chain import answer_question as lc_answer  # noqa: E402


def main() -> None:
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/papers"
    question = sys.argv[2] if len(sys.argv) > 2 else "What are small language models?"

    print(">> Ingesting into LangChain (Chroma collection: 'papers')...")
    lc_ingest.ingest_directory(folder)
    print(">> Ingesting into LlamaIndex (Chroma collection: 'papers_llamaindex')...")
    li.ingest_directory(folder)

    print("\n" + "=" * 72)
    print(f"QUESTION: {question}")
    print("=" * 72)

    lc = lc_answer(question)
    print("\n----- 🔗 LangChain -----")
    print(lc["answer"])
    lc_src = sorted({s["arxiv_id"] for s in lc["sources"] if s.get("arxiv_id")})
    print(f"sources: {lc_src}  |  chunks: {lc['retrieved_chunks']}")

    out = li.answer_question(question)
    print("\n----- 🦙 LlamaIndex -----")
    print(out["answer"])
    li_src = sorted({s["source"] for s in out["sources"] if s.get("source")})
    print(f"sources: {li_src}  |  chunks: {out['retrieved_chunks']}")
    print("\n" + "=" * 72)


if __name__ == "__main__":
    main()

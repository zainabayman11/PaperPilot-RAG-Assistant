"""Paper-summary index — SUMMARY-LEVEL retrieval.

For each paper we generate ONE structured LLM summary (title, contribution,
method, dataset, results, limitations, keywords) and store it in its own vector
collection (`paper_summaries`). General or comparative questions ("compare the
papers", "which paper is about efficiency?") are answered from these summaries
instead of raw chunks — cheaper and more coherent than stitching fragments.

Build it once:   python -m scripts.build_summaries
Query it:        engine="summary" in /ask, or python -m src.summaries "<question>"
"""

import json

import chromadb
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .config import PROJECT_ROOT, settings
from .llm_factory import get_llm
from .vectorstore import get_embeddings, get_vectorstore, list_papers

SUMMARY_COLLECTION = "paper_summaries"
SUMMARY_JSON = PROJECT_ROOT / "data" / "paper_summaries.json"

_BUILD_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a research assistant. Summarize the paper using ONLY the text "
            "provided. Output EXACTLY these labelled lines:\n"
            "Title: ...\nContribution: ...\nMethod: ...\nDataset: ...\n"
            "Results: ...\nLimitations: ...\nKeywords: ...\n"
            "If something is not in the text, write 'not stated'.",
        ),
        ("human", "Paper text:\n\n{text}\n\nStructured summary:"),
    ]
)

_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer using ONLY the provided paper summaries. If the answer is not "
            'there, reply exactly: "I don\'t have enough information in the provided '
            'papers to answer that." Cite the paper titles you used.',
        ),
        ("human", "Paper summaries:\n\n{context}\n\nQuestion: {question}\n\nAnswer:"),
    ]
)


def _summary_store() -> Chroma:
    return Chroma(
        collection_name=SUMMARY_COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.vectorstore_path),
    )


def _paper_text(arxiv_id: str, max_chars: int = 12000) -> str:
    """Concatenate a paper's chunks (in order) up to a character budget."""
    data = get_vectorstore()._collection.get(  # noqa: SLF001
        where={"arxiv_id": arxiv_id}, include=["documents", "metadatas"]
    )
    pairs = sorted(
        zip(data.get("metadatas", []), data.get("documents", [])),
        key=lambda p: p[0].get("chunk_id", ""),
    )
    text = ""
    for _, doc in pairs:
        text += doc + "\n"
        if len(text) >= max_chars:
            break
    return text[:max_chars]


def build_summaries() -> list[dict]:
    """Generate one structured summary per paper and store it in the index."""
    chain = _BUILD_PROMPT | get_llm() | StrOutputParser()

    # reset the collection for a clean rebuild
    client = chromadb.PersistentClient(path=str(settings.vectorstore_path))
    try:
        client.delete_collection(SUMMARY_COLLECTION)
    except Exception:  # noqa: BLE001
        pass
    store = _summary_store()

    summaries = []
    for paper in list_papers():
        aid = paper["arxiv_id"]
        text = _paper_text(aid)
        if not text.strip():
            continue
        summary = chain.invoke({"text": text}).strip()
        title = paper.get("title") or aid
        store.add_texts(
            [summary],
            metadatas=[{"arxiv_id": aid, "title": title}],
            ids=[f"summary_{aid}"],
        )
        summaries.append({"arxiv_id": aid, "title": title, "summary": summary})
        print(f"  summarized [{aid}]")

    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summaries


def answer_question(question: str, top_k: int = 4, provider: str | None = None) -> dict:
    """Answer a question from the paper-summary index."""
    docs = _summary_store().as_retriever(search_kwargs={"k": top_k}).invoke(question)
    if not docs:
        return {
            "answer": "No paper summaries built yet. Run: "
            "python -m scripts.build_summaries",
            "sources": [],
            "retrieved_chunks": 0,
            "framework": "summary",
        }
    context = "\n\n---\n\n".join(
        f"[{d.metadata.get('title')}]\n{d.page_content}" for d in docs
    )
    chain = _ANSWER_PROMPT | get_llm(provider=provider) | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    sources = [
        {
            "arxiv_id": d.metadata.get("arxiv_id"),
            "title": d.metadata.get("title"),
            "source": None,
            "page": None,
            "section": "Summary",
            "chunk_id": None,
        }
        for d in docs
    ]
    return {
        "answer": answer.strip(),
        "sources": sources,
        "retrieved_chunks": len(docs),
        "framework": "summary",
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build_summaries()
    else:
        q = " ".join(sys.argv[1:]) or "Which papers focus on efficiency of SLMs?"
        result = answer_question(q)
        print(f"\nQ: {q}\n\nA: {result['answer']}\n")
        print("Sources:", [s["title"] for s in result["sources"]])

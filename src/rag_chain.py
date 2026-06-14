"""Query pipeline: question -> retrieve -> ground -> generate -> answer + sources.

This is step 5-9 of the RAG pipeline. The two features that make this more than
a toy:
  1. GROUNDING GUARDRAIL — the system prompt forces the model to answer ONLY
     from retrieved context and to say "I don't know" otherwise. This is the
     core defence against hallucination ("Responsible AI" in the JD).
  2. SOURCE ATTRIBUTION — every answer ships with the exact chunks it used
     (arxiv_id, paper title, page, chunk_id), so claims are verifiable.
"""

import re

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .config import settings
from .llm_factory import get_llm
from .vectorstore import get_vectorstore

SYSTEM_PROMPT = """You are PaperPilot, a precise research assistant that answers \
questions about academic papers.

Rules you MUST follow:
1. Answer ONLY using the provided context below. Do not use any outside knowledge.
2. If the context does not contain the answer, reply exactly:
   "I don't have enough information in the provided papers to answer that."
3. Be concise and technically accurate.
4. When you state a fact, mention which paper supports it using its arxiv_id \
(shown in square brackets in the context).
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "Context from research papers:\n\n{context}\n\n"
            "Question: {question}\n\nGrounded answer:",
        ),
    ]
)


def _format_context(docs: list[Document]) -> str:
    """Render retrieved chunks into a labelled context block for the prompt."""
    blocks = []
    for d in docs:
        tag = (
            f"[arxiv_id={d.metadata.get('arxiv_id', '?')} | "
            f"page={d.metadata.get('page', '?')}]"
        )
        blocks.append(f"{tag}\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)


def _to_sources(docs: list[Document]) -> list[dict]:
    """Turn retrieved chunks into a clean, JSON-friendly source list."""
    return [
        {
            "arxiv_id": d.metadata.get("arxiv_id"),
            "title": d.metadata.get("title"),
            "source": d.metadata.get("source"),
            "page": d.metadata.get("page"),
            "section": d.metadata.get("section"),
            "chunk_id": d.metadata.get("chunk_id"),
        }
        for d in docs
    ]


# Domain acronyms — expanded in the RETRIEVAL query so a short query like
# "What is SLM?" matches passages that spell out "small language model". The LLM
# still receives the ORIGINAL question. (A general version would use LLM-based
# query rewriting — see the roadmap.)
_ACRONYMS = {
    "slm": "small language model", "slms": "small language models",
    "llm": "large language model", "llms": "large language models",
    "rag": "retrieval augmented generation", "rope": "rotary positional embedding",
    "lora": "low-rank adaptation", "qlora": "quantized low-rank adaptation",
    "moe": "mixture of experts", "nlp": "natural language processing",
    "rmsnorm": "root mean square normalization",
}


def _expand_query(question: str) -> str:
    """Append spelled-out forms of any known acronyms to help retrieval."""
    low = question.lower()
    extra = [
        exp for word in set(re.findall(r"[a-zA-Z]+", low))
        if (exp := _ACRONYMS.get(word)) and exp not in low
    ]
    return f"{question} ({', '.join(extra)})" if extra else question


def _build_where(
    paper: str | None = None,
    section: str | None = None,
    year: int | None = None,
) -> dict | None:
    """Build a ChromaDB metadata filter from paper / section / year."""
    conds = []
    if paper:
        conds.append({"arxiv_id": paper})
    if year:
        conds.append({"year": int(year)})
    if section:
        conds.append({"section": section})
    else:
        # By default, EXCLUDE figure/table captions from text retrieval — short
        # captions otherwise crowd out the real prose. Pick section="Caption"
        # explicitly to search captions.
        conds.append({"section": {"$ne": "Caption"}})
    # `conds` always has at least the section condition now.
    return conds[0] if len(conds) == 1 else {"$and": conds}


def answer_question(
    question: str,
    top_k: int | None = None,
    provider: str | None = None,
    paper: str | None = None,
    section: str | None = None,
    year: int | None = None,
) -> dict:
    """Run the full RAG query and return answer + sources + diagnostics.

    Retrieval can be restricted via ChromaDB metadata filtering:
      * `paper`   — a single arxiv_id ("ask within this paper")
      * `section` — e.g. "Method", "Results", "Caption"
      * `year`    — publication year
    """
    top_k = top_k or settings.top_k

    # 5-6) RETRIEVE the top-k most relevant chunks via vector similarity,
    # optionally filtered by paper / section / year.
    search_kwargs: dict = {"k": top_k}
    where = _build_where(paper, section, year)
    if where:
        search_kwargs["filter"] = where
    retriever = get_vectorstore().as_retriever(search_kwargs=search_kwargs)
    docs = retriever.invoke(_expand_query(question))

    if not docs:
        if where:
            msg = (
                "No chunks matched your filters (paper / section / year). "
                "Try removing a filter or widening the search."
            )
        else:
            msg = (
                "No papers have been ingested yet. Ingest a paper first "
                "(e.g. POST /ingest with an arXiv ID)."
            )
        return {
            "answer": msg,
            "sources": [],
            "retrieved_chunks": 0,
            "framework": "langchain",
        }

    # 7) GROUND — inject retrieved context into the prompt.
    # 8) GENERATE — LLM produces an answer constrained to that context.
    chain = PROMPT | get_llm(provider=provider) | StrOutputParser()
    answer = chain.invoke(
        {"context": _format_context(docs), "question": question}
    )

    # 9) RETURN answer with verifiable sources.
    return {
        "answer": answer.strip(),
        "sources": _to_sources(docs),
        "retrieved_chunks": len(docs),
        "framework": "langchain",
    }


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What problem does the attention mechanism solve?"
    result = answer_question(q)
    print(f"\nQ: {q}\n")
    print(f"A: {result['answer']}\n")
    print("Sources:")
    for s in result["sources"]:
        print(f"  - {s['arxiv_id']} | page {s['page']} | {s['chunk_id']}")

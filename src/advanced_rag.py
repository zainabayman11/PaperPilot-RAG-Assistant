"""Advanced retrieval: Parent-Child chunking + high-recall + cross-encoder re-ranking.

This solves the "right chunk not in top-k" problem the *basic* pipeline showed
during evaluation, using three standard RAG techniques:

1. PARENT-CHILD  (Parent Document Retriever)
   - Split each paper into large PARENT chunks (~2000 chars) for full context.
   - Split each parent into small CHILD chunks (~400 chars) for precise matching.
   - Embed the CHILDREN (precise vector search) but return the PARENTS (rich,
     uncut context) — best of both worlds.

2. HIGH-RECALL RETRIEVAL
   - Retrieve MANY child chunks (k=20) so the relevant text is almost never
     missed, then map them up to their de-duplicated parents.

3. CROSS-ENCODER RE-RANKING
   - A cross-encoder reads (query, passage) TOGETHER and scores true relevance
     (unlike a bi-encoder comparing two separate vectors). Keep only the top N
     parents for the LLM -> the explicit definition rises to the top, noise and
     cost drop.

Pipeline:  query -> [child vector search k=20] -> [dedupe to parents]
                 -> [cross-encoder re-rank -> top 4 parents] -> grounded LLM answer
"""

import shutil
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    ParentDocumentRetriever,
)
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.storage import LocalFileStore
from langchain_classic.storage._lc_store import create_kv_docstore
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import PROJECT_ROOT, settings
from .ingest import _load_file, _safe_paper_id
from .llm_factory import get_llm
from .rag_chain import PROMPT, _format_context, _to_sources
from .vectorstore import get_embeddings

CHILD_COLLECTION = "papers_children"
PARENT_STORE_DIR = PROJECT_ROOT / "vectorstore" / "parentdocs"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Big parents keep full context; small children give precise vector matches.
PARENT_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
CHILD_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)


def _child_vectorstore() -> Chroma:
    return Chroma(
        collection_name=CHILD_COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.vectorstore_path),
    )


def _parent_docstore():
    PARENT_STORE_DIR.mkdir(parents=True, exist_ok=True)
    return create_kv_docstore(LocalFileStore(str(PARENT_STORE_DIR)))


def get_parent_retriever(k: int = 20) -> ParentDocumentRetriever:
    """Stages 1+2: search small children, return their (deduped) big parents."""
    return ParentDocumentRetriever(
        vectorstore=_child_vectorstore(),
        docstore=_parent_docstore(),
        child_splitter=CHILD_SPLITTER,
        parent_splitter=PARENT_SPLITTER,
        search_kwargs={"k": k},
    )


def get_reranking_retriever(k: int = 20, top_n: int = 4) -> ContextualCompressionRetriever:
    """Stage 3: re-rank candidate parents with a cross-encoder, keep top_n."""
    reranker = CrossEncoderReranker(
        model=HuggingFaceCrossEncoder(model_name=RERANK_MODEL), top_n=top_n
    )
    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=get_parent_retriever(k=k),
    )


def reset_index() -> None:
    """Wipe the advanced child collection + parent store (for a clean re-ingest)."""
    client = chromadb.PersistentClient(path=str(settings.vectorstore_path))
    try:
        client.delete_collection(CHILD_COLLECTION)
    except Exception:  # noqa: BLE001 - may not exist yet
        pass
    if PARENT_STORE_DIR.exists():
        shutil.rmtree(PARENT_STORE_DIR, ignore_errors=True)


def ingest_file(file_path: str | Path, metadata: dict | None = None) -> dict:
    """Ingest one file (PDF/DOCX/TXT) through the parent-child retriever."""
    path = Path(file_path)
    metadata = dict(metadata or {})
    metadata.setdefault("arxiv_id", _safe_paper_id(path.stem))
    metadata.setdefault("title", path.stem)
    metadata.setdefault("source", path.name)

    pages = _load_file(path)
    for page in pages:
        page.metadata.update(metadata)

    # add_documents splits each page into parents -> children, embeds children,
    # and stores parents in the docstore.
    get_parent_retriever().add_documents(pages)
    return {
        "source": path.name,
        "arxiv_id": metadata["arxiv_id"],
        "pages": len(pages),
    }


def answer_question(
    question: str, k: int = 20, top_n: int = 4, provider: str | None = None
) -> dict:
    """Full advanced query: parent-child retrieve -> re-rank -> grounded answer."""
    docs: list[Document] = get_reranking_retriever(k=k, top_n=top_n).invoke(question)
    if not docs:
        return {
            "answer": "No papers in the advanced index yet. Run: "
            'python -m scripts.ingest_advanced "<folder>"',
            "sources": [],
            "retrieved_chunks": 0,
            "framework": "langchain-advanced",
        }

    chain = PROMPT | get_llm(provider=provider) | StrOutputParser()
    answer = chain.invoke({"context": _format_context(docs), "question": question})
    return {
        "answer": answer.strip(),
        "sources": _to_sources(docs),
        "retrieved_chunks": len(docs),
        "framework": "langchain-advanced",
    }


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What is a small language model?"
    result = answer_question(q)
    print(f"\nQ: {q}\n\nA: {result['answer']}\n")
    print(f"(re-ranked parents used: {result['retrieved_chunks']})")
    for s in result["sources"]:
        print(f"  - {s.get('arxiv_id')} | page {s.get('page')}")

"""Parallel RAG implementation using LlamaIndex — for comparison with the
LangChain pipeline in `rag_chain.py`.

Same logical pipeline, different framework:
  PDFs -> nodes (chunks) -> HF embeddings -> Chroma -> retrieve -> Groq -> answer

Design note (interview talking point):
  This uses a SEPARATE Chroma collection ("<name>_llamaindex") so it never
  clashes with the LangChain index. The LangChain pipeline stays the primary
  path behind the API/Web UI; LlamaIndex lives here to demonstrate framework
  breadth and to power the side-by-side comparison in `scripts/compare.py`.

What this shows vs LangChain:
  * LlamaIndex is more "batteries-included" for RAG: SimpleDirectoryReader +
    VectorStoreIndex + as_query_engine() do ingestion, chunking, retrieval and
    response synthesis in a few lines.
  * LangChain is lower-level and more composable (LCEL, tools, LangGraph),
    which is why it's the primary engine here and the path to agents later.
"""

from pathlib import Path

import chromadb
from llama_index.core import (
    PromptTemplate,
    Settings as LISettings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.vector_stores.chroma import ChromaVectorStore

from .config import settings

LLAMA_COLLECTION = f"{settings.collection_name}_llamaindex"

# Same grounding guardrail as the LangChain prompt, expressed as a QA template.
_GROUNDED_QA = PromptTemplate(
    "Context information from research papers is below.\n"
    "---------------------\n{context_str}\n---------------------\n"
    "Answer the question using ONLY the context above. If the answer is not in "
    'the context, reply exactly: "I don\'t have enough information in the '
    'provided papers to answer that."\n'
    "Question: {query_str}\nGrounded answer: "
)


def _configure() -> None:
    """Wire the SAME embedding model + Groq LLM + chunking into LlamaIndex."""
    LISettings.embed_model = HuggingFaceEmbedding(model_name=settings.embedding_model)
    LISettings.llm = Groq(model=settings.groq_model, api_key=settings.groq_api_key)
    LISettings.chunk_size = settings.chunk_size
    LISettings.chunk_overlap = settings.chunk_overlap


def _vector_store() -> ChromaVectorStore:
    client = chromadb.PersistentClient(path=str(settings.vectorstore_path))
    collection = client.get_or_create_collection(LLAMA_COLLECTION)
    return ChromaVectorStore(chroma_collection=collection)


def ingest_directory(folder: str | Path) -> dict:
    """Ingest every PDF in a folder into the LlamaIndex Chroma collection.

    Resets the collection first so repeated runs don't accumulate duplicates.
    """
    _configure()
    client = chromadb.PersistentClient(path=str(settings.vectorstore_path))
    try:
        client.delete_collection(LLAMA_COLLECTION)
    except Exception:  # noqa: BLE001 - collection may not exist yet
        pass
    docs = SimpleDirectoryReader(
        input_dir=str(folder), required_exts=[".pdf"]
    ).load_data()
    storage = StorageContext.from_defaults(vector_store=_vector_store())
    VectorStoreIndex.from_documents(docs, storage_context=storage)
    return {"documents": len(docs)}


def answer_question(question: str, top_k: int | None = None) -> dict:
    """Query the LlamaIndex index and return answer + sources (same shape)."""
    _configure()
    index = VectorStoreIndex.from_vector_store(_vector_store())
    engine = index.as_query_engine(
        similarity_top_k=top_k or settings.top_k,
        text_qa_template=_GROUNDED_QA,
        # "compact" stuffs all context into ONE grounded prompt — avoids the
        # "refine" mode's meta-artifacts ("Rewrite"/"Repeat") and makes the
        # grounding guardrail actually hold.
        response_mode="compact",
    )
    response = engine.query(question)

    from pathlib import Path

    from .ingest import _safe_paper_id

    sources = []
    for node in response.source_nodes:
        md = node.node.metadata
        fname = md.get("file_name") or ""
        stem = Path(fname).stem
        sources.append(
            {
                "arxiv_id": _safe_paper_id(stem) if stem else None,
                "title": stem or None,
                "source": fname or None,
                "page": md.get("page_label"),
                "section": None,
                "score": round(node.score, 3) if node.score is not None else None,
            }
        )

    return {
        "answer": str(response).strip(),
        "sources": sources,
        "retrieved_chunks": len(response.source_nodes),
        "framework": "llamaindex",
    }


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What are small language models?"
    result = answer_question(q)
    print(f"\nQ: {q}\n\nA: {result['answer']}\n")
    for s in result["sources"]:
        print(f"  - {s['source']} | page {s['page']} | score {s['score']}")

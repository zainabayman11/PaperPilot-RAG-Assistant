"""Ingestion pipeline: file -> pages -> chunks -> embeddings -> Chroma.

Run once per document; the query side reads from the same Chroma collection.
Supports PDF, DOCX, and TXT — from a local path, an uploaded file, a folder, or
an arXiv ID.

Paper-aware extras (make it more than a generic PDF chatbot):
  * SECTION tagging — each chunk is labelled with its section (Abstract, Method,
    Results, ...) via header heuristics, so you can filter retrieval by section.
  * CAPTION extraction — figure/table captions ("Figure 3: ...", "Table 2: ...")
    become their own retrievable chunks, since key results often live there.
  * YEAR metadata — for filtering by publication year.
"""

import re
import shutil
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .arxiv_fetcher import fetch_paper
from .config import settings
from .vectorstore import delete_paper, get_vectorstore

# File types we can ingest from disk / uploads.
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

# Heuristic section-header detector (works for most academic papers).
_SECTION_RE = re.compile(
    r"^\s*(?:\d+\.?\s+)?(Abstract|Introduction|Related Work|Background|"
    r"Methodology|Methods|Method|Approach|Experimental Setup|Experiments|"
    r"Evaluation|Results|Discussion|Limitations|Limitation|"
    r"Conclusions|Conclusion|References)\b",
    re.IGNORECASE | re.MULTILINE,
)

# Figure / table caption detector.
_CAPTION_RE = re.compile(
    r"((?:Table|Figure|Fig\.?)\s+\d+[:.]?\s+.{12,280})",
    re.IGNORECASE,
)

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def _build_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _load_file(path: Path) -> list:
    """Load a document into LangChain Documents, picking a loader by extension."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return PyPDFLoader(str(path)).load()
    if ext == ".docx":
        from langchain_community.document_loaders import Docx2txtLoader

        return Docx2txtLoader(str(path)).load()
    if ext == ".txt":
        from langchain_community.document_loaders import TextLoader

        return TextLoader(str(path), encoding="utf-8").load()
    raise ValueError(
        f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
    )


def _safe_paper_id(stem: str) -> str:
    """Derive a stable id from a filename: arXiv id if present, else a slug."""
    match = re.search(r"\d{4}\.\d{4,5}", stem)
    if match:
        return match.group(0)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return slug[:60] or "paper"


# --------------------------- paper-aware helpers ---------------------------
_SECTION_MAP = {
    "abstract": "Abstract", "introduction": "Introduction",
    "related work": "Related Work", "background": "Related Work",
    "method": "Method", "methods": "Method", "methodology": "Method",
    "approach": "Method", "experimental setup": "Experiments",
    "experiments": "Experiments", "evaluation": "Experiments",
    "results": "Results", "discussion": "Discussion",
    "limitation": "Limitations", "limitations": "Limitations",
    "conclusion": "Conclusion", "conclusions": "Conclusion",
    "references": "References",
}


def _normalize_section(name: str) -> str:
    return _SECTION_MAP.get(name.strip().lower(), name.title())


def _tag_sections(chunks: list) -> None:
    """Tag each chunk with the most recent section header seen (reading order)."""
    current = "Body"
    for ch in chunks:
        found = _SECTION_RE.findall(ch.page_content)
        if found:
            current = _normalize_section(found[-1])
        ch.metadata["section"] = current


def _extract_captions(pages: list) -> list:
    """Pull figure/table captions into their own retrievable chunks."""
    seen: set = set()
    caps: list = []
    for page in pages:
        for m in _CAPTION_RE.finditer(page.page_content):
            text = " ".join(m.group(1).split())
            key = text[:80].lower()
            if key in seen:
                continue
            seen.add(key)
            cap = Document(page_content=text, metadata=dict(page.metadata))
            cap.metadata["section"] = "Caption"
            caps.append(cap)
    return caps[:40]  # cap to avoid flooding the index with captions


def _detect_year(pages: list) -> int | None:
    text = " ".join(p.page_content for p in pages[:2])
    years = [int(y) for y in _YEAR_RE.findall(text) if 1990 <= int(y) <= 2030]
    return max(years) if years else None


def _clean_metadata(md: dict) -> dict:
    """Drop None values — ChromaDB only accepts str/int/float/bool."""
    return {k: v for k, v in md.items() if v is not None}


# ------------------------------- ingestion -------------------------------
def ingest_file(file_path: str | Path, metadata: dict | None = None) -> dict:
    """Load one file (PDF/DOCX/TXT), split, tag, embed, and store it in Chroma."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Keep a copy under papers_path so the file is servable via /pdf (clickable
    # citations) even when it was ingested from an external folder.
    try:
        settings.papers_path.mkdir(parents=True, exist_ok=True)
        dest = settings.papers_path / path.name
        if path.resolve() != dest.resolve() and not dest.exists():
            shutil.copy2(path, dest)
    except Exception:  # noqa: BLE001 - serving a PDF is best-effort
        pass

    metadata = dict(metadata or {})
    arxiv_id = metadata.get("arxiv_id") or _safe_paper_id(path.stem)
    metadata.setdefault("title", path.stem)

    # 1) LOAD
    pages = _load_file(path)

    # year (from metadata if given, else detected from the text)
    if not metadata.get("year"):
        year = _detect_year(pages)
        if year:
            metadata["year"] = year

    # 2) SPLIT + section tags, then add figure/table captions as their own chunks
    chunks = _build_splitter().split_documents(pages)
    _tag_sections(chunks)
    all_chunks = chunks + _extract_captions(pages)

    # 3) ENRICH METADATA (keep the per-chunk section, add paper-level fields)
    for i, chunk in enumerate(all_chunks):
        section = chunk.metadata.get("section", "Body")
        chunk.metadata.update(_clean_metadata(metadata))
        chunk.metadata["section"] = section
        chunk.metadata["source"] = path.name
        chunk.metadata["arxiv_id"] = arxiv_id
        chunk.metadata["chunk_id"] = f"{arxiv_id}_{i:04d}"
        chunk.metadata = _clean_metadata(chunk.metadata)

    # 4) STORE — idempotent: wipe any previous version of this document first.
    deleted = delete_paper(arxiv_id)
    get_vectorstore().add_documents(
        all_chunks, ids=[c.metadata["chunk_id"] for c in all_chunks]
    )

    return {
        "arxiv_id": arxiv_id,
        "source": path.name,
        "chunks": len(all_chunks),
        "captions": len(all_chunks) - len(chunks),
        "replaced_existing": deleted > 0,
        "title": metadata.get("title"),
    }


# Backward-compatible alias.
ingest_pdf = ingest_file


def ingest_arxiv(arxiv_id_or_url: str) -> dict:
    """Fetch a paper from arXiv and ingest it end-to-end."""
    info = fetch_paper(arxiv_id_or_url)
    meta = {"arxiv_id": info["arxiv_id"], "title": info["title"]}
    if info.get("published"):
        meta["year"] = int(info["published"][:4])
    result = ingest_file(info["pdf_path"], metadata=meta)
    result["title"] = info["title"]
    return result


def ingest_directory(folder: str | Path, pattern: str = "*") -> list[dict]:
    """Ingest every supported file (PDF/DOCX/TXT) in a local folder."""
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    files = sorted(
        p
        for p in folder.glob(pattern)
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(
            f"No supported files {sorted(SUPPORTED_EXTENSIONS)} found in {folder}"
        )

    return [ingest_file(f) for f in files]


if __name__ == "__main__":
    import sys

    ids = sys.argv[1:] or ["1706.03762"]
    for raw_id in ids:
        print(f"Ingesting {raw_id} ...")
        out = ingest_arxiv(raw_id)
        print(f"  -> {out['chunks']} chunks ({out['captions']} captions) | {out['title']}")

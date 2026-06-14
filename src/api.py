"""FastAPI service exposing the RAG pipeline over REST.

Endpoints:
  GET  /health   -> liveness check
  GET  /papers   -> list ingested papers
  POST /ingest   -> fetch + ingest one or more arXiv papers
  POST /ask      -> ask a grounded question, get answer + sources

Run:  uvicorn src.api:app --reload
Docs: http://localhost:8000/docs   (auto-generated Swagger UI)
"""

import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import PROJECT_ROOT, settings
from .ingest import SUPPORTED_EXTENSIONS, ingest_arxiv, ingest_file
from .rag_chain import answer_question
from .vectorstore import list_papers

WEB_DIR = PROJECT_ROOT / "web"

app = FastAPI(
    title="PaperPilot",
    description="Citation-grounded RAG assistant for arXiv research papers.",
    version="0.1.0",
)


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """Serve the single-page web UI at the root URL."""
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/pdf/{filename}", include_in_schema=False)
def get_pdf(filename: str) -> FileResponse:
    """Serve an ingested source PDF so citations are clickable in the UI."""
    safe_name = Path(filename).name  # strip any path traversal
    path = settings.papers_path / safe_name
    if not path.exists() or path.suffix.lower() != ".pdf":
        raise HTTPException(status_code=404, detail=f"PDF not found: {safe_name}")
    # inline -> the browser DISPLAYS the PDF (in an iframe / new tab) instead of
    # downloading it.
    return FileResponse(
        str(path),
        media_type="application/pdf",
        headers={"Content-Disposition": "inline"},
    )


# ----------------------------- Schemas -----------------------------
class IngestRequest(BaseModel):
    arxiv_ids: list[str] = Field(
        ...,
        description="arXiv IDs or URLs to ingest.",
        examples=[["1706.03762", "https://arxiv.org/abs/2005.11401"]],
    )


class AskRequest(BaseModel):
    question: str = Field(..., examples=["What is multi-head attention?"])
    top_k: int | None = Field(
        default=None, description="How many chunks to retrieve (defaults to .env)."
    )
    engine: str = Field(
        default="langchain",
        description="Which RAG engine: langchain | advanced | llamaindex",
    )
    paper: str | None = Field(
        default=None,
        description="Restrict retrieval to one paper (arxiv_id). LangChain engine only.",
    )
    section: str | None = Field(
        default=None,
        description="Restrict to a section, e.g. Method/Results/Caption. LangChain only.",
    )
    year: int | None = Field(
        default=None, description="Restrict to a publication year. LangChain only."
    )


class Source(BaseModel):
    arxiv_id: str | None = None
    title: str | None = None
    source: str | None = None
    page: int | None = None
    section: str | None = None
    chunk_id: str | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    retrieved_chunks: int
    framework: str = "langchain"


# ----------------------------- Routes ------------------------------
@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/papers")
def papers() -> dict:
    return {"papers": list_papers()}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    if not req.arxiv_ids:
        raise HTTPException(status_code=400, detail="Provide at least one arXiv ID.")
    results = []
    for raw_id in req.arxiv_ids:
        try:
            results.append(ingest_arxiv(raw_id))
        except Exception as exc:  # noqa: BLE001 - surface a clean error to the client
            raise HTTPException(
                status_code=400, detail=f"Failed to ingest '{raw_id}': {exc}"
            ) from exc
    return {"ingested": results}


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)) -> dict:
    """Upload one or more files (PDF/DOCX/TXT) and ingest them from the browser."""
    settings.papers_path.mkdir(parents=True, exist_ok=True)
    results = []
    for f in files:
        name = Path(f.filename or "").name
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: '{name}'. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}",
            )
        dest = settings.papers_path / name
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)
        try:
            results.append(ingest_file(dest))
        except Exception as exc:  # noqa: BLE001 - surface a clean error to the client
            raise HTTPException(
                status_code=400, detail=f"Failed to ingest '{name}': {exc}"
            ) from exc
    return {"ingested": results}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    engine = (req.engine or "langchain").lower()
    try:
        if engine == "summary":
            from .summaries import answer_question as engine_answer

            result = engine_answer(req.question, top_k=req.top_k or 4)
        elif engine == "llamaindex":
            from .llamaindex_pipeline import answer_question as engine_answer

            result = engine_answer(req.question, top_k=req.top_k)
        elif engine == "advanced":
            from .advanced_rag import answer_question as engine_answer

            result = engine_answer(req.question)
        else:  # langchain (default) — supports paper / section / year filtering
            result = answer_question(
                req.question,
                top_k=req.top_k,
                paper=req.paper,
                section=req.section,
                year=req.year,
            )
    except ImportError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Engine '{engine}' needs extra packages installed: {exc}",
        ) from exc

    return AskResponse(**result)

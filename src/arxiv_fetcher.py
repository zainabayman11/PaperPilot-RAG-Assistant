"""Fetch papers from arXiv by ID or URL.

This is the "data pipeline" entry point: instead of manually downloading PDFs,
the user passes an arXiv ID (e.g. "1706.03762") or any arXiv URL, and we pull
the PDF + rich metadata (title, authors, date) programmatically.
"""

import re
from pathlib import Path

import arxiv
import requests

from .config import settings

# Matches arXiv IDs in the modern format, e.g. 1706.03762 or 2310.06825v2
_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")


def normalize_arxiv_id(value: str) -> str:
    """Extract a clean arXiv ID from an ID, an abs/pdf URL, or a messy string."""
    match = _ARXIV_ID_RE.search(value.strip())
    if not match:
        raise ValueError(
            f"Could not parse an arXiv ID from: '{value}'. "
            "Expected something like '1706.03762' or "
            "'https://arxiv.org/abs/1706.03762'."
        )
    return match.group(1)


def fetch_paper(arxiv_id_or_url: str, out_dir: Path | None = None) -> dict:
    """Download a paper's PDF and return its metadata.

    Returns a dict with: arxiv_id, title, authors, published, summary, pdf_path.
    """
    arxiv_id = normalize_arxiv_id(arxiv_id_or_url)
    out_dir = out_dir or settings.papers_path
    out_dir.mkdir(parents=True, exist_ok=True)

    client = arxiv.Client()
    search = arxiv.Search(id_list=[arxiv_id])
    result = next(client.results(search), None)
    if result is None:
        raise ValueError(f"No arXiv paper found for ID '{arxiv_id}'.")

    filename = f"{arxiv_id}.pdf"
    dest = out_dir / filename

    # Download the PDF. Prefer the arxiv library helper, but fall back to a
    # direct HTTP download — different arxiv library versions expose this
    # differently (some no longer have Result.download_pdf).
    pdf_url = getattr(result, "pdf_url", None) or f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    try:
        result.download_pdf(dirpath=str(out_dir), filename=filename)
    except AttributeError:
        resp = requests.get(
            pdf_url, timeout=60, headers={"User-Agent": "PaperPilot/0.1"}
        )
        resp.raise_for_status()
        dest.write_bytes(resp.content)

    return {
        "arxiv_id": arxiv_id,
        "title": result.title.strip().replace("\n", " "),
        "authors": [a.name for a in result.authors],
        "published": result.published.strftime("%Y-%m-%d") if result.published else None,
        "summary": result.summary.strip().replace("\n", " "),
        "pdf_path": str(out_dir / filename),
    }

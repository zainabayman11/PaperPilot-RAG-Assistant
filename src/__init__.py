"""PaperPilot — a citation-grounded RAG assistant for arXiv research papers."""

import os
import sys

# The embedding model is downloaded once during setup and cached locally. Default
# to HuggingFace "offline" mode so loading it never hangs on a slow or
# SSL-inspected network checking the Hub for updates. These run BEFORE any
# transformers/huggingface_hub import (this package is imported first).
# Override by exporting HF_HUB_OFFLINE=0 if you ever need to download a new model.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# Force UTF-8 console output so emoji / Unicode (paper titles, etc.) don't crash
# on Windows terminals using a non-UTF-8 code page (e.g. cp1256 / Arabic).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

__version__ = "0.1.0"

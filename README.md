# 📄 PaperPilot — Citation-Grounded RAG Assistant for Research Papers

> Ask natural-language questions about research papers and get **grounded answers
> with exact source citations**. A research-paper-aware RAG system with **four
> selectable retrieval engines**, section/paper/year filtering, and a paper-summary
> index — built on LangChain, ChromaDB, HuggingFace embeddings, a Groq LLM, and
> FastAPI.

---

## 🎯 Problem

Researchers and engineers drown in papers. Reading a dense PDF to find one
detail ("which dataset did they use? what's the learning rate?") is slow, and
asking a raw LLM is unreliable — it **hallucinates** facts and invents
citations.

## 💡 Solution

PaperPilot is a **Retrieval-Augmented Generation (RAG)** system. It retrieves the
most relevant passages from papers you've ingested, feeds *only* those passages
to the LLM, and returns an answer **plus the exact chunks it used** (paper ID +
page). If the answer isn't in the papers, it says so instead of guessing.

---

## 🧭 Architecture

**Ingestion** (`src/ingest.py`) — once per paper:
```
PDF / DOCX / TXT   (folder · upload · arXiv ID)
   → Load (PyPDFLoader)
   → Split into overlapping chunks
   → Tag each chunk with its SECTION (Abstract / Method / Results …)
   → Extract Figure/Table CAPTIONS as their own chunks
   → Detect YEAR
   → Embed (HuggingFace all-MiniLM-L6-v2)
   → ChromaDB (collection: papers)   + copy PDF so citations are clickable
```

**Query** — four selectable retrieval engines, all grounded + cited:

| Engine | How it retrieves | Best for |
|---|---|---|
| `langchain` (basic) | top-k chunk vector search (+ paper/section/year filters) | specific facts |
| `advanced` | child search (k=20) → parents → **cross-encoder re-rank** → top 4 | hard / ambiguous questions |
| `llamaindex` | LlamaIndex query engine (its own collection) | framework comparison |
| `summary` | searches one **LLM summary per paper** | general / comparative questions |

```
question → retrieve (engine-specific) → grounded prompt
        → LLM (Groq · Llama-3.3-70B) → answer + sources  (+ "I don't know" guardrail)
```

**Serve** (`src/api.py` + `web/index.html`): FastAPI REST API + single-page Web UI
with engine / section / paper dropdowns, file upload, and clickable PDF citations.

Each engine uses its own ChromaDB collection: `papers` (basic) · `papers_children`
+ parent docstore (advanced) · `papers_llamaindex` · `paper_summaries`.

---

## 🧱 RAG Pipeline

```
arXiv ID / URL
   └─► Fetch PDF (arxiv)                  ── data pipeline
        └─► Load pages (PyPDFLoader)
             └─► Split into overlapping chunks (RecursiveCharacterTextSplitter)
                  └─► Embed (HuggingFace all-MiniLM-L6-v2)
                       └─► Store in ChromaDB (with rich metadata)
                                                        ── INGESTION (ingest.py)
─────────────────────────────────────────────────────────────────────────────
question
   └─► Embed query ─► Retrieve top-k chunks (Chroma similarity)
        └─► Inject context into a grounded prompt
             └─► LLM (Groq · Llama-3.3-70B) generates answer
                  └─► Return answer + sources + #chunks
                                                        ── QUERY (rag_chain.py)
```

1. Load arXiv PDF documents
2. Split documents into overlapping chunks
3. Generate embeddings using HuggingFace Sentence Transformers
4. Store chunks + metadata in ChromaDB
5. Convert the user query into an embedding
6. Retrieve the top-k most relevant chunks
7. Inject retrieved context into a grounded prompt
8. Generate an answer constrained to that context
9. Return the answer **with its sources**

---

## 🛠️ Tech Stack

| Layer | Choice | Why |
|---|---|---|
| Orchestration | **LangChain** (LCEL) | Standard RAG building blocks, clean chains |
| LLM | **Groq · Llama-3.3-70B** | Free + extremely fast inference (low RAG latency) |
| Embeddings | **HuggingFace `all-MiniLM-L6-v2`** | Free, local, CPU-friendly |
| Vector DB | **ChromaDB** | Local persistence + metadata filtering |
| PDF / data | **pypdf + arxiv** | Programmatic paper fetching & parsing |
| API | **FastAPI + Pydantic** | Typed REST API with auto Swagger docs |
| Web UI | **Vanilla JS + FastAPI** | Single-page front-end, no build step |
| Re-ranker | **cross-encoder `ms-marco-MiniLM-L-6-v2`** | Advanced-engine retrieval precision |
| Summary index | **per-paper LLM summaries** | Summary-level retrieval |
| Alt. RAG impl | **LlamaIndex** | Parallel implementation (framework comparison) |

> 🔌 **Provider-agnostic:** switch the LLM to OpenAI, Gemini, or local Ollama by
> editing a single line in `.env` — no code changes.

---

## 🚀 Quick Start

### 1. Install
```bash
python -m venv venv
venv\Scripts\activate          # Windows  (use: source venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```
> ⚡ **Faster, LangChain-only install** (skips LlamaIndex — the whole app still
> runs, only `scripts/compare.py` needs the extras):
> `pip install -r requirements-core.txt`

### 2. Configure
```bash
copy .env.example .env          # Windows  (use: cp on macOS/Linux)
# then open .env and paste your free Groq key from https://console.groq.com/keys
```

### 3. Add papers
```bash
# Option A: fetch from arXiv by ID/URL
python -m src.ingest 1706.03762 2005.11401

# Option B: ingest a whole folder of PDFs you already have
python -m scripts.ingest_folder "D:/path/to/your/papers"
```

### 4. Run the end-to-end demo (no server needed)
```bash
python -m scripts.demo
```

### 5. Or run the API + Web UI
```bash
uvicorn src.api:app --reload
# Web UI:   http://localhost:8000/
# API docs: http://localhost:8000/docs   (auto-generated Swagger)
```

```bash
# Ingest a paper
curl -X POST http://localhost:8000/ingest \
     -H "Content-Type: application/json" \
     -d "{\"arxiv_ids\": [\"1706.03762\"]}"

# Ask a grounded question
curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d "{\"question\": \"What is multi-head attention?\"}"
```

### 6. Compare LangChain vs LlamaIndex (bonus)
```bash
python -m scripts.compare "D:/path/to/your/papers" "What are small language models?"
```

---

## 📦 Example Output

```json
{
  "answer": "Small language models are compact models designed to reduce compute
             and memory cost while keeping competitive task performance, often via
             distillation, pruning, or quantization. [2506.02153]",
  "sources": [
    { "arxiv_id": "2506.02153", "title": "Small Language Models are the Future",
      "page": 2, "chunk_id": "2506.02153_0007" }
  ],
  "retrieved_chunks": 4,
  "framework": "langchain"
}
```

---

## 🚀 Advanced Retrieval (Parent-Child + Re-ranking)

The basic pipeline retrieves fixed-size chunks by vector similarity. Evaluation
exposed its weakness: on a dense, overlapping corpus the exact fact often ranks
*below* top-k. The advanced pipeline ([`src/advanced_rag.py`](src/advanced_rag.py))
fixes this with three standard techniques:

1. **Parent-Child chunking** — embed small *child* chunks (~400 chars) for precise
   matching, but return their large *parent* chunks (~2000 chars) so the LLM gets
   full, uncut context.
2. **High-recall retrieval** — pull the top **20** children (high recall), then
   de-duplicate up to their parents.
3. **Cross-encoder re-ranking** — a cross-encoder (`ms-marco-MiniLM-L-6-v2`)
   re-scores the candidate parents by true query–passage relevance and keeps the
   top **4** for the LLM (less noise, lower cost).

```
query → child vector search (k=20) → dedupe to parents
      → cross-encoder re-rank → top 4 parents → grounded LLM answer
```

**Result:** on *"What is SLM?"* the basic pipeline hedged ("the context does not
explicitly define SLM…"), while the advanced pipeline returned a clean, complete
definition.

```bash
python -m scripts.ingest_advanced "D:/path/to/papers"   # build the index once
python -m src.advanced_rag "What is SLM?"               # query it
```

---

## 📊 Evaluation

A lightweight, offline harness in [`src/evaluation.py`](src/evaluation.py)
measures two things over [`tests/eval_questions.json`](tests/eval_questions.json):

- **Retrieval hit rate** — did we retrieve a chunk from the expected paper?
- **Answer fact coverage** — does the answer contain the expected key facts?

It also includes a **negative test**: an out-of-scope question that the system
*should refuse* to answer — verifying the anti-hallucination guardrail.

```bash
python -m src.evaluation              # basic engine
python -m src.evaluation advanced     # any engine: advanced / summary / llamaindex
python -m src.evaluation all          # compare ALL engines -> data/eval_comparison.json
```

> 🧪 **Note — the harness is engine-aware and JSON-logged.** Run it per engine to
> compare them; every run is saved to `data/eval_<engine>.json`, and `all` writes
> a combined `data/eval_comparison.json`. This turns the engine comparison into
> **numbers** — e.g. the advanced engine scores higher on faithful answers than
> the basic one.

---

## 🗂️ Project Structure

```
PaperPilot-RAG-Assistant/
├── data/papers/            # downloaded PDFs (gitignored)
├── src/
│   ├── config.py           # all settings (pydantic-settings + .env)
│   ├── llm_factory.py      # provider-agnostic LLM selection
│   ├── vectorstore.py      # embeddings + Chroma helpers
│   ├── arxiv_fetcher.py    # download papers by ID/URL
│   ├── ingest.py           # load → split → embed → store
│   ├── rag_chain.py        # retrieve → ground → generate → cite
│   ├── evaluation.py       # retrieval + faithfulness metrics
│   ├── advanced_rag.py     # parent-child + cross-encoder re-ranking
│   ├── summaries.py        # paper-summary index (summary-level retrieval)
│   ├── llamaindex_pipeline.py  # parallel RAG impl (LlamaIndex)
│   └── api.py              # FastAPI REST service + serves the Web UI
├── web/index.html          # single-page Web UI (no build step)
├── scripts/
│   ├── demo.py             # end-to-end demo (no server)
│   ├── ingest_folder.py    # ingest a local folder of PDFs
│   ├── ingest_advanced.py  # build the parent-child index
│   ├── build_summaries.py  # build the paper-summary index
│   ├── inspect_db.py       # view what's inside the vector store
│   └── compare.py          # LangChain vs LlamaIndex side-by-side
├── tests/eval_questions.json
├── vectorstore/chroma/     # Chroma persistence (gitignored)
├── requirements.txt
├── .env.example
├── README.md
└── GUIDE.md                # deep-dive: architecture & design decisions
```

---

## 🧩 Challenges & Lessons Learned

| Challenge | How I solved it |
|---|---|
| **Scientific PDFs are messy** (multi-column, tables, equations) — chunks can split mid-sentence | `RecursiveCharacterTextSplitter` with overlap so context that straddles a boundary isn't lost; page numbers kept in metadata for citations |
| **Re-ingesting a paper created duplicate chunks** | Made ingestion **idempotent** — delete a paper's old chunks (by `arxiv_id`) before adding new ones |
| **The LLM answered from its own knowledge / hallucinated** | A strict **grounding prompt** ("answer only from context, else say *I don't know*") + a **negative test** in the evaluation that verifies refusals |
| **Choosing `chunk_size` / `top_k` was guesswork** | Turned it into a measurable decision via the **evaluation harness** (retrieval hit-rate) |
| **Running LangChain *and* LlamaIndex over one DB risked collisions** | Isolated them in **separate Chroma collections** (`papers` vs `papers_llamaindex`) |
| **Avoiding vendor lock-in** | A **provider-agnostic LLM factory** — switch Groq/OpenAI/Gemini/Ollama from `.env` |

---

## ⚠️ Limitations

- Keyword-based evaluation is a proxy, not a semantic judge (see *Future Work*).
- PDF parsing of complex tables/figures is lossy (a known RAG challenge).
- No re-ranker yet — retrieval is pure vector similarity.

## 🔭 Future Improvements

> ✅ **Done:** parent-child chunking + cross-encoder re-ranking —
> see [Advanced Retrieval](#-advanced-retrieval-parent-child--re-ranking).

- **LLM-as-judge / RAGAS** metrics (faithfulness, answer relevancy).
- **Hybrid search** (BM25 + dense) and **query rewriting**.
- **Multi-agent** extension (LangGraph): planner → retriever → critic.
- Dockerfile + CI for reproducible deployment.

### 📚 Paper-Specific Roadmap

Going beyond a generic PDF chatbot — making the system *research-paper aware*:

| Idea | Status | Why it matters for papers |
|---|---|---|
| **Ask within one paper** (metadata filter) | ✅ Done | Scope answers to a single selected paper |
| **Helpful "I don't know"** (UI hint) | ✅ Done | Suggests picking a paper / Advanced engine / higher top-k |
| **Section-aware chunking** (Abstract/Method/Results) | ✅ Done | Each chunk tagged with its section |
| **Filter by section / year** | ✅ Done | "only Results", "only 2025" |
| **Paper-summary index** (contribution, method, results) | ✅ Done | Summary-level retrieval for general/comparative Qs |
| **Table & figure-caption extraction** | ✅ Done | Captions become their own retrievable chunks |
| **Caption isolation** (excluded from default retrieval) | ✅ Done | Short captions don't crowd out real prose |
| **Acronym query expansion** (SLM → small language model) | ✅ Done | Short acronym queries match the spelled-out text |
| Filter by auto-detected **topic** | 🔜 Planned | needs a topic classifier |
| Real **table-content** extraction (camelot/pdfplumber) | 🔜 Planned | parse table cells, not just captions |

**Four retrieval engines** are now selectable (Web dropdown or `/ask` `engine`
field): `langchain` (basic) · `advanced` (parent-child + re-rank) · `llamaindex` ·
`summary` (paper-summary index). The LangChain engine also accepts `paper`,
`section`, and `year` filters.

```bash
python -m scripts.build_summaries          # build the summary index (once)
python -m src.summaries "Compare the papers on SLM efficiency"   # summary-level query
```

---

*Built as a portfolio project to demonstrate production-minded RAG engineering.*

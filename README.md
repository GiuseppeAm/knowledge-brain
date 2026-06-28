# Knowledge Brain — PageIndex + Agentic RAG

> A personal knowledge base over your Google Drive, queryable in natural language through two interchangeable retrieval systems you can compare side by side.

![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Claude API](https://img.shields.io/badge/Claude_API-Anthropic-D97757)
![ChromaDB](https://img.shields.io/badge/ChromaDB-local-FFB000)
![PageIndex](https://img.shields.io/badge/PageIndex-vectorless-5A3FFF)

---

## What it is

A single-user knowledge base built from documents in a Google Drive folder, asked questions in plain language (Italian or English). It ships **two retrieval engines** behind one chat interface and a three-way toggle to run them individually or head-to-head. PageIndex needs **no vector database** — it reasons over hierarchical JSON trees stored on disk. The Agentic RAG engine is the conventional vector-search baseline it's measured against.

![PageIndex answer with reasoning trace and clickable citation](docs/screenshots/pageindex.png)

## How it works — dual architecture

The two engines share the same corpus, the same Claude model for answering, and the same citation format. The only variable is the retrieval mechanism, which makes the comparison clean.

| **PageIndex** (vectorless, tree reasoning) | **Agentic RAG** (vector search, CRAG loop) |
| --- | --- |
| **Offline:** build a hierarchical tree per document (titles + per-node summaries), then a corpus-level tree with per-document descriptions. | **Offline:** chunk each document (~500 tokens, 50 overlap) and embed with OpenAI `text-embedding-3-small` into ChromaDB. |
| **R1 — Corpus navigation:** Claude reads the corpus tree and reasons which document(s) are relevant. | **Search:** `search_corpus(query)` returns top-k chunks with cosine scores. |
| **R2 — Tree search:** Claude reads node summaries and selects the relevant section(s). | **Evaluate:** the agent judges sufficiency against a confidence threshold. |
| **R3 — Extraction:** pull the actual page text for selected nodes. | **Refine:** if insufficient, reformulate and search again (max 3 rounds). |
| **R4 — Answer:** Claude answers with document / section / page citations. | **Answer:** Claude answers from the gathered chunks, or declines if nothing qualifies. |

Every hop is logged and shown in an expandable reasoning panel, so retrieval is traceable rather than a similarity black box.

**Evaluation (16 real queries, LLM-as-judge):** PageIndex scored **2.94/3** vs Agentic RAG **2.62/3**, with **0 vs 2 hallucinations** and **16/16 vs 14/16** citation precision. PageIndex's edge concentrates in cross-document and targeted queries; the two tie on discovery and multi-section. See [EVAL_REPORT.md](EVAL_REPORT.md).

## Features

- **Three-mode toggle** — PageIndex, Agentic RAG, or Compare (both engines streamed in parallel, side by side).
- **Automatic OCR** for scanned PDFs (`ocrmypdf` + Tesseract, `ita+eng`), applied in-place before indexing.
- **Incremental Google Drive sync** — only new or modified files are re-downloaded and re-indexed.
- **Expandable reasoning panel** — R1/R2 hops for PageIndex, CRAG rounds for RAG, persisted per message.
- **PDF viewer** with clickable citations that jump to the cited page and highlight the extracted section.
- **IT/EN language toggle** — full UI translation, persisted in `localStorage`.
- **Settings drawer** with live API status (Anthropic, OpenAI, Google Drive, ChromaDB) and the active backend configuration.

![Compare mode: PageIndex and Agentic RAG answering the same query side by side](docs/screenshots/compare.png)

## Tech stack

| Layer | Technology |
| --- | --- |
| Backend | Python 3.11, FastAPI, Anthropic SDK |
| PageIndex engine | [PageIndex](https://github.com/VectifyAI/PageIndex) package (Claude via LiteLLM) |
| RAG engine | ChromaDB (local), OpenAI `text-embedding-3-small` |
| OCR | `ocrmypdf`, Tesseract, Ghostscript |
| Frontend | Single-file HTML/CSS/JS, no framework |
| Storage | JSON trees on disk + local ChromaDB |
| Drive | Google Drive API v3 + OAuth2 (read-only) |

> Runs on Windows. The PageIndex indexer is launched as a subprocess against a dedicated interpreter at `C:\kbpi\` (see Setup); these paths are currently hardcoded in `backend/drive_sync.py`.

## Prerequisites

- **Python 3.11+**
- **Tesseract OCR** with the `ita+eng` language packs (default Windows path `C:\Program Files\Tesseract-OCR\`)
- **Ghostscript** (required by `ocrmypdf`; default `C:\Program Files\gs\`)
- **Anthropic account** — API key. Tier 2 is recommended; large documents (>50 pages) can exhaust Tier 1 rate limits during tree building.
- **OpenAI account** — API key, used only for RAG embeddings.
- **Google Cloud project** with the Drive API enabled and an OAuth client (`credentials.json`).

## Setup

The project uses **two virtual environments**: the main app venv, and a separate `C:\kbpi\` venv that carries the PageIndex/LiteLLM dependencies (kept isolated because of a Windows path-length conflict with some LiteLLM files).

1. **Clone the repository**
   ```bash
   git clone <repo-url>
   cd Knowledge_Base_AI_Retrieval
   ```

2. **Create the main venv and install dependencies**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   pip install chromadb openai tiktoken
   ```
   > The RAG layer (`chromadb`, `openai`, `tiktoken`) is required by `backend/rag/` but not yet listed in `requirements.txt`; install it explicitly until the file is updated.

3. **Create the PageIndex venv at `C:\kbpi\`**
   ```bash
   python -m venv C:\kbpi
   C:\kbpi\Scripts\activate
   pip install litellm pymupdf PyPDF2 pyyaml python-dotenv ocrmypdf
   deactivate
   ```
   The PageIndex package itself is vendored at `experiments/pageindex/` and added to `sys.path` by the indexer — there is nothing extra to install for it.

4. **Configure environment variables**

   Copy `.env.example` to `.env` and fill in:
   ```ini
   ANTHROPIC_API_KEY=sk-ant-...
   OPENAI_API_KEY=sk-...
   GOOGLE_DRIVE_FOLDER_ID=<the Drive folder id to index>
   GOOGLE_CREDENTIALS_PATH=./credentials.json
   GOOGLE_TOKEN_PATH=./token.json
   ```
   > `OPENAI_API_KEY` is read by `backend/config.py` but missing from the current `.env.example`; add it manually.

5. **Set up Google Drive API access**

   In your Google Cloud project, enable the Drive API, create an **OAuth 2.0 Desktop** client, and download the credentials as `credentials.json` into the project root. The first sync opens a browser consent flow and writes `token.json` automatically. The requested scope is read-only (`drive.readonly`).

6. **Start the server**
   ```bash
   venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000
   ```
   Then open <http://localhost:8000>. (`Apri App.bat` does the same and launches the browser.)

7. **Run the first sync**

   In the right-hand Documents panel, click **Authorize Drive**, complete the consent flow, then click **Sync**. Each document is downloaded, OCR'd if scanned, indexed by PageIndex, and embedded into ChromaDB. Documents become queryable as soon as they finish indexing.

## Project structure

```
backend/
  config.py            # single source of truth: models, paths, retrieval + RAG params
  main.py              # FastAPI app, endpoints, SSE streaming, serves the frontend
  drive_sync.py        # Drive OAuth + incremental sync; orchestrates OCR -> PageIndex -> RAG
  pageindex/
    indexer.py         # subprocess entrypoint, run by the C:\kbpi\ interpreter
    retriever.py       # R1-R4 reasoning pipeline
    corpus_index.py    # corpus-level "knowledge brain" tree (cross-document layer)
    summarize.py       # node-summary post-processing (throttled, retry-on-empty)
  rag/
    indexer.py         # chunking + embedding into ChromaDB (PDF and DOCX)
    retriever.py       # CRAG-style agent loop
frontend/
  index.html           # entire UI: chat, compare view, reasoning panel, PDF viewer, settings
data/                  # gitignored - not in the repo
  documents/           # downloaded source files (OCR'd in place when scanned)
  indexes/             # per-document PageIndex trees + corpus_index.json + knowledge_tree.json
  chroma/              # local ChromaDB store
experiments/
  pageindex/           # vendored PageIndex package (on sys.path for the indexer)
  eval_compare.py      # the PageIndex-vs-RAG evaluation harness
  ...                  # OCR/tree-quality test scripts, migration tooling
EVAL_REPORT.md         # evaluation results
requirements.txt
.env.example
```

## Evaluation results

9 documents, 16 queries across five categories, judged by `claude-haiku-4-5` on a 0–3 scale. Full breakdown in [EVAL_REPORT.md](EVAL_REPORT.md).

| Metric | PageIndex | Agentic RAG |
| --- | --- | --- |
| Mean score | **2.94 / 3** | 2.62 / 3 |
| Win / Tie / Loss | 5 / 10 / 1 | 1 / 10 / 5 |
| Hallucinations | **0 / 16** | 2 / 16 |
| Citation precision | **16 / 16** | 14 / 16 |
| Mean latency | 19 s | 20 s |

By category, PageIndex dominates cross-document (3.00 vs 1.50) and targeted (3.00 vs 2.75) queries; the engines tie on discovery and multi-section.

## Limitations

- **Single-user, local-first.** Remote access requires the host PC to stay on; there is no hosted deployment.
- **Anthropic Tier 2 recommended.** Documents over ~50 pages can exhaust Tier 1 token-per-minute limits during tree building.
- **DOCX citations lack page numbers.** Word documents are chunked by heading, so `start_page`/`end_page` are reported as 0.
- **RAG on cross-document queries.** The Agentic RAG engine shows structural hallucinations when an answer must be assembled from several documents — the main gap behind its lower eval score.
- **Windows-only paths.** The PageIndex subprocess and OCR binaries are referenced by absolute `C:\` paths in `backend/drive_sync.py`.

## Contributing

Issues and pull requests are welcome. This is a personal research project, so expect Windows-specific assumptions and a single-user design.

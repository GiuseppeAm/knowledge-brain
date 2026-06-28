"""
FastAPI server — entry point.
Run with: uvicorn backend.main:app --reload --port 8000
"""

import json
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse, RedirectResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import (
    BASE_DIR, INDEXES_DIR,
    TREE_MODEL, RETRIEVAL_MODEL, SYSTEM_PROMPT, TEMPERATURE,
    MAX_SECTIONS, MAX_DEPTH, MAX_TOKENS_PER_NODE,
    MAX_PAGES_PER_NODE, TOC_CHECK_PAGES,
    ADD_NODE_SUMMARY, ADD_DOC_DESCRIPTION,
)
from backend.drive_sync import (
    get_sync_status,
    start_sync_thread,
    build_drive_tree,
    load_corpus_index,
    is_authenticated,
    get_auth_url,
    exchange_code,
)
from backend.pageindex.retriever import generate_answer_stream, RetrievalSettings
from backend.rag.indexer import index_document_rag, index_all_documents_rag, get_rag_stats
from backend.rag.retriever import rag_retrieve_and_answer
from backend.pageindex.corpus_index import (
    build_knowledge_tree,
    load_knowledge_tree,
    save_knowledge_tree,
    serialize_for_r1,
)

app = FastAPI(title="Knowledge Base AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── serve frontend ────────────────────────────────────────────────────────────

FRONTEND_DIR = BASE_DIR / "frontend"


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    index = FRONTEND_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return HTMLResponse(content=index.read_text(encoding="utf-8"))


# ── config (read-only) ────────────────────────────────────────────────────────

@app.get("/api/config")
async def get_config():
    from backend.config import (
        ANTHROPIC_API_KEY, OPENAI_API_KEY,
        OPENAI_EMBEDDING_MODEL, RAG_CHUNK_SIZE, RAG_CHUNK_OVERLAP,
        RAG_N_RESULTS, RAG_MAX_ROUNDS, RAG_CONFIDENCE_THRESHOLD,
        RAG_MIN_CONFIDENT_CHUNKS, CHROMA_DB_PATH,
    )
    return {
        "retrieval": {
            "model": RETRIEVAL_MODEL,
            "temperature": TEMPERATURE,
            "max_sections": MAX_SECTIONS,
            "max_depth": MAX_DEPTH,
            "max_tokens_per_node": MAX_TOKENS_PER_NODE,
            "system_prompt": SYSTEM_PROMPT,
        },
        "indexing": {
            "model": TREE_MODEL,
            "max_tokens_per_node": MAX_TOKENS_PER_NODE,
            "max_pages_per_node": MAX_PAGES_PER_NODE,
            "toc_check_pages": TOC_CHECK_PAGES,
            "add_node_summary": ADD_NODE_SUMMARY,
            "add_doc_description": ADD_DOC_DESCRIPTION,
        },
        "rag": {
            "embedding_model": OPENAI_EMBEDDING_MODEL,
            "chunk_size": RAG_CHUNK_SIZE,
            "chunk_overlap": RAG_CHUNK_OVERLAP,
            "n_results": RAG_N_RESULTS,
            "max_rounds": RAG_MAX_ROUNDS,
            "confidence_threshold": RAG_CONFIDENCE_THRESHOLD,
            "min_confident_chunks": RAG_MIN_CONFIDENT_CHUNKS,
            "chroma_db_path": CHROMA_DB_PATH,
        },
        "apis": {
            "anthropic": bool(ANTHROPIC_API_KEY),
            "openai": bool(OPENAI_API_KEY),
            "google_drive": is_authenticated(),
        },
    }


# ── Google OAuth ─────────────────────────────────────────────────────────────

@app.get("/api/auth/status")
async def auth_status():
    return {"authenticated": is_authenticated()}


@app.get("/api/auth/google")
async def auth_google():
    """Redirect browser to Google OAuth consent screen."""
    url = get_auth_url()
    return RedirectResponse(url)


@app.get("/api/auth/callback")
async def auth_callback(code: str, error: str = None):
    """Google redirects here after user authorizes."""
    if error:
        return HTMLResponse(f"""
        <html><body style="font-family:sans-serif;background:#0f1117;color:#e2e4f0;display:flex;
        align-items:center;justify-content:center;height:100vh;margin:0">
        <div style="text-align:center">
          <h2 style="color:#e05c5c">❌ Autorizzazione negata</h2>
          <p>{error}</p>
          <a href="/" style="color:#6c6fff">Torna all'app</a>
        </div></body></html>
        """)
    try:
        exchange_code(code)
        return HTMLResponse("""
        <html><body style="font-family:sans-serif;background:#0f1117;color:#e2e4f0;display:flex;
        align-items:center;justify-content:center;height:100vh;margin:0">
        <div style="text-align:center">
          <h2 style="color:#4caf7d">✅ Google Drive autorizzato!</h2>
          <p>Puoi chiudere questa finestra e tornare all'app.</p>
          <script>setTimeout(()=>window.close(),2000)</script>
        </div></body></html>
        """)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ── sync ──────────────────────────────────────────────────────────────────────

class SyncRequest(BaseModel):
    force_reindex: bool = False


class RagIndexRequest(BaseModel):
    doc_id: Optional[str] = None   # None = indicizza tutti i documenti


@app.post("/api/sync")
async def trigger_sync(req: SyncRequest = SyncRequest()):
    status = get_sync_status()
    if status["running"]:
        raise HTTPException(status_code=409, detail="Sync already in progress")
    start_sync_thread(force_reindex=req.force_reindex)
    return {"status": "started"}


@app.get("/api/sync/status")
async def sync_status():
    return get_sync_status()


# ── documents ─────────────────────────────────────────────────────────────────

@app.get("/api/documents/tree")
async def documents_tree():
    return build_drive_tree()


@app.get("/api/documents/{doc_id}/file")
async def serve_document_file(doc_id: str):
    corpus = load_corpus_index()
    doc = corpus.get("files", {}).get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    local_path = Path(doc.get("local_path", ""))
    if not local_path.exists():
        raise HTTPException(status_code=404, detail="File not found on disk")
    suffix = local_path.suffix.lower()
    media = "application/pdf" if suffix == ".pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    return FileResponse(
        str(local_path), media_type=media,
        headers={"Content-Disposition": "inline"},
    )


@app.get("/api/documents/stats")
async def documents_stats():
    corpus = load_corpus_index()
    files = corpus.get("files", {})
    total = len(files)
    indexed = sum(1 for f in files.values() if f.get("status") == "indexed")
    return {
        "total": total,
        "indexed": indexed,
        "last_sync": corpus.get("last_sync"),
    }


# ── chat ──────────────────────────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    query: str
    conversation_history: list[ChatMessage] = []
    selected_document_ids: Optional[list[str]] = None
    search_all: bool = True
    mode: str = "pageindex"  # "pageindex" | "rag" | "compare" (rag/compare: Phase 2)


@app.post("/api/chat")
async def chat(req: ChatRequest):
    selected = None if req.search_all else req.selected_document_ids
    history = [{"role": m.role, "content": m.content}
               for m in req.conversation_history]

    async def event_stream():
        if req.mode == "rag":
            rs = RetrievalSettings()
            async for event in rag_retrieve_and_answer(
                query=req.query,
                conversation_history=history,
                selected_doc_ids=selected,
                settings=rs,
            ):
                yield f"data: {event.to_json()}\n\n"

        elif req.mode == "compare":
            import asyncio as _aio
            rs = RetrievalSettings()
            queue: _aio.Queue = _aio.Queue()
            _DONE = object()

            async def _run_pi():
                async for chunk in generate_answer_stream(
                    query=req.query,
                    conversation_history=history,
                    selected_ids=selected,
                ):
                    try:
                        ev = json.loads(chunk)
                        ev["source"] = "pageindex"
                        await queue.put(json.dumps(ev, ensure_ascii=False))
                    except Exception:
                        await queue.put(chunk)
                await queue.put(_DONE)

            async def _run_rag():
                async for event in rag_retrieve_and_answer(
                    query=req.query,
                    conversation_history=history,
                    selected_doc_ids=selected,
                    settings=rs,
                ):
                    try:
                        ev = json.loads(event.to_json())
                        ev["source"] = "rag"
                        await queue.put(json.dumps(ev, ensure_ascii=False))
                    except Exception:
                        await queue.put(event.to_json())
                await queue.put(_DONE)

            task_pi = _aio.create_task(_run_pi())
            task_rag = _aio.create_task(_run_rag())
            done = 0
            while done < 2:
                item = await queue.get()
                if item is _DONE:
                    done += 1
                else:
                    yield f"data: {item}\n\n"

        else:  # mode == "pageindex" (default)
            async for chunk in generate_answer_stream(
                query=req.query,
                conversation_history=history,
                selected_ids=selected,
            ):
                yield f"data: {chunk}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── corpus ────────────────────────────────────────────────────────────────────

@app.get("/api/corpus")
async def get_corpus():
    kt = load_knowledge_tree()
    if kt is None:
        raise HTTPException(status_code=404, detail="knowledge_tree.json not found — run POST /api/corpus/rebuild")
    return kt


@app.get("/api/corpus/r1_prompt")
async def get_r1_prompt():
    kt = load_knowledge_tree()
    if kt is None:
        raise HTTPException(status_code=404, detail="knowledge_tree.json not found — run POST /api/corpus/rebuild")
    return {"prompt": serialize_for_r1(kt)}


@app.post("/api/corpus/rebuild")
async def rebuild_corpus():
    sync_state = load_corpus_index()
    kt = build_knowledge_tree(str(INDEXES_DIR), sync_state)
    save_knowledge_tree(kt)
    return {
        "status": "rebuilt",
        "total_docs": kt["stats"]["total_docs"],
        "total_folders": kt["stats"]["total_folders"],
        "built_at": kt["built_at"],
    }


# ── RAG index ─────────────────────────────────────────────────────────────────

_rag_index_state: dict = {"running": False, "last_result": None}
_rag_index_lock = threading.Lock()


def _run_rag_index(doc_id: Optional[str]) -> None:
    with _rag_index_lock:
        _rag_index_state["running"] = True
    try:
        if doc_id:
            corpus = load_corpus_index()
            meta = corpus.get("files", {}).get(doc_id, {})
            if meta.get("local_path"):
                n = index_document_rag(doc_id, meta["name"], meta["local_path"])
                result: dict = {
                    "indexed": [{"doc_id": doc_id, "name": meta["name"], "chunks": n}],
                    "skipped": [],
                    "failed": [],
                }
            else:
                result = {
                    "indexed": [],
                    "skipped": [{"doc_id": doc_id, "reason": "no local_path"}],
                    "failed": [],
                }
        else:
            result = index_all_documents_rag()
    except Exception as exc:
        result = {"error": str(exc)}
    finally:
        with _rag_index_lock:
            _rag_index_state["running"] = False
            _rag_index_state["last_result"] = result


@app.post("/api/index/rag")
async def index_rag(req: RagIndexRequest = RagIndexRequest()):
    with _rag_index_lock:
        if _rag_index_state["running"]:
            raise HTTPException(status_code=409, detail="RAG indexing already in progress")
    t = threading.Thread(target=_run_rag_index, args=(req.doc_id,), daemon=True)
    t.start()
    return {"status": "started", "doc_id": req.doc_id or "all"}


@app.get("/api/index/rag/status")
async def rag_index_status():
    with _rag_index_lock:
        state = dict(_rag_index_state)
    return {**state, "collection": get_rag_stats()}

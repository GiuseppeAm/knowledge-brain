"""
Google Drive synchronisation — OAuth2, incremental sync, dynamic folder discovery.
"""

import json
import subprocess
import time
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import PyPDF2

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
import io

from backend.config import (
    GOOGLE_CREDENTIALS_PATH,
    GOOGLE_TOKEN_PATH,
    GOOGLE_SCOPES,
    GOOGLE_DRIVE_FOLDER_ID,
    DOCUMENTS_DIR,
    INDEXES_DIR,
    CORPUS_INDEX_FILE,
    SUPPORTED_EXTENSIONS,
)
from backend.pageindex.corpus_index import (
    find_doc_in_tree,
    load_knowledge_tree,
    save_knowledge_tree,
    update_knowledge_tree,
)

OAUTH_REDIRECT_URI = "http://localhost:8000/api/auth/callback"

_KBPI_PYTHON = Path(r"C:\kbpi\Scripts\python.exe")
_KBPI_OCR = Path(r"C:\kbpi\Scripts\ocrmypdf.exe")
_INDEXER_SCRIPT = Path(__file__).parent / "pageindex" / "indexer.py"

# Flow salvato in memoria tra get_auth_url() e exchange_code()
_pending_flow: Optional[Flow] = None

# ── auth ──────────────────────────────────────────────────────────────────────

def is_authenticated() -> bool:
    token_path = Path(GOOGLE_TOKEN_PATH)
    if not token_path.exists():
        return False
    try:
        creds = Credentials.from_authorized_user_file(str(token_path), GOOGLE_SCOPES)
        if creds.valid:
            return True
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            with open(str(token_path), "w") as f:
                f.write(creds.to_json())
            return True
    except Exception:
        pass
    return False


def get_auth_url() -> str:
    """Create a Flow, store it, and return the authorization URL."""
    global _pending_flow
    _pending_flow = Flow.from_client_secrets_file(
        str(Path(GOOGLE_CREDENTIALS_PATH)),
        scopes=GOOGLE_SCOPES,
        redirect_uri=OAUTH_REDIRECT_URI,
    )
    auth_url, _ = _pending_flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )
    return auth_url


def exchange_code(code: str) -> None:
    """Exchange OAuth code using the stored Flow (preserves code_verifier)."""
    global _pending_flow
    if _pending_flow is None:
        # fallback: rebuild flow without PKCE
        _pending_flow = Flow.from_client_secrets_file(
            str(Path(GOOGLE_CREDENTIALS_PATH)),
            scopes=GOOGLE_SCOPES,
            redirect_uri=OAUTH_REDIRECT_URI,
        )
    _pending_flow.fetch_token(code=code)
    creds = _pending_flow.credentials
    with open(str(Path(GOOGLE_TOKEN_PATH)), "w") as f:
        f.write(creds.to_json())
    _pending_flow = None


def get_drive_service():
    token_path = Path(GOOGLE_TOKEN_PATH)
    creds = Credentials.from_authorized_user_file(str(token_path), GOOGLE_SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        with open(str(token_path), "w") as f:
            f.write(creds.to_json())
    return build("drive", "v3", credentials=creds)


# ── corpus index helpers ──────────────────────────────────────────────────────

def load_corpus_index() -> dict:
    if CORPUS_INDEX_FILE.exists():
        with open(CORPUS_INDEX_FILE, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    return {"files": {}, "folders": {}, "last_sync": None}


def save_corpus_index(index: dict) -> None:
    INDEXES_DIR.mkdir(parents=True, exist_ok=True)
    with open(CORPUS_INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)


# ── sync state (in-memory, accessible via /api/sync/status) ──────────────────

_sync_state = {
    "running": False,
    "progress": 0,
    "total": 0,
    "current_file": "",
    "last_sync": None,
    "error": None,
    "log": [],
}
_sync_lock = threading.Lock()


def get_sync_status() -> dict:
    with _sync_lock:
        return dict(_sync_state)


def _update_sync(running=None, progress=None, total=None,
                 current_file=None, error=None, log_line=None):
    with _sync_lock:
        if running is not None:
            _sync_state["running"] = running
        if progress is not None:
            _sync_state["progress"] = progress
        if total is not None:
            _sync_state["total"] = total
        if current_file is not None:
            _sync_state["current_file"] = current_file
        if error is not None:
            _sync_state["error"] = error
        if log_line is not None:
            _sync_state["log"].append(log_line)
            _sync_state["log"] = _sync_state["log"][-50:]  # keep last 50 lines


# ── drive traversal ───────────────────────────────────────────────────────────

def _list_folder(service, folder_id: str) -> list[dict]:
    """Return all files and sub-folders directly inside folder_id."""
    items = []
    page_token = None
    while True:
        resp = service.files().list(
            q=f"'{folder_id}' in parents and trashed=false",
            fields="nextPageToken, files(id, name, mimeType, modifiedTime, parents)",
            pageToken=page_token,
            pageSize=200,
        ).execute()
        items.extend(resp.get("files", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return items


def _discover_structure(service, folder_id: str,
                        folder_path: str = "/") -> tuple[dict, list[dict]]:
    """
    Recursively discover all folders and supported documents under folder_id.
    Returns (folders_map, files_list).
    folders_map: {folder_id: {name, path, parent_id}}
    files_list:  [{id, name, mimeType, modifiedTime, folder_path, folder_id}]
    """
    folders_map: dict[str, dict] = {}
    files_list: list[dict] = []

    def _recurse(fid: str, path: str):
        items = _list_folder(service, fid)
        for item in items:
            mime = item["mimeType"]
            name = item["name"]
            if mime == "application/vnd.google-apps.folder":
                sub_path = f"{path}{name}/"
                folders_map[item["id"]] = {
                    "id": item["id"],
                    "name": name,
                    "path": sub_path,
                    "parent_id": fid,
                }
                _recurse(item["id"], sub_path)
            else:
                ext = Path(name).suffix.lower()
                if ext in SUPPORTED_EXTENSIONS:
                    files_list.append({
                        "id": item["id"],
                        "name": name,
                        "mimeType": mime,
                        "modifiedTime": item["modifiedTime"],
                        "folder_path": path,
                        "folder_id": fid,
                    })

    _recurse(folder_id, folder_path)
    return folders_map, files_list


# ── download & index ──────────────────────────────────────────────────────────

def _download_file(service, file_id: str, dest_path: Path, retries: int = 3) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            request = service.files().get_media(fileId=file_id)
            with io.FileIO(str(dest_path), "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            return
        except Exception as exc:
            if attempt == retries:
                raise
            wait = 5 * attempt
            _update_sync(log_line=f"  Download attempt {attempt} failed ({exc}), retry in {wait}s…")
            time.sleep(wait)


def _safe_folder_name(path: str) -> str:
    """Convert drive path to safe filesystem path segment."""
    return path.strip("/").replace("/", "__")


# ── indexing helpers ──────────────────────────────────────────────────────────

class UnindexableError(Exception):
    """File cannot be indexed and must not be retried until modified on Drive."""
    pass


def _analyze_pdf(path: Path) -> tuple[int, int]:
    """Return (total_chars, n_pages). Returns (0, 0) on any read error."""
    try:
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            n_pages = len(reader.pages)
            chars = sum(len(page.extract_text() or "") for page in reader.pages)
            return chars, n_pages
    except Exception:
        return 0, 0


def _preflight_check(path: Path) -> None:
    """Raise UnindexableError for files that can never be indexed."""
    if path.stat().st_size == 0:
        raise UnindexableError("file vuoto (0 bytes)")
    if path.suffix.lower() == ".pdf":
        try:
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                if reader.is_encrypted:
                    raise UnindexableError("PDF cifrato (password-protected)")
        except UnindexableError:
            raise
        except Exception:
            pass  # let page_index surface any other error


def _run_ocr(pdf_path: Path) -> None:
    """OCR a scanned PDF in-place. Raises RuntimeError on failure."""
    tmp = pdf_path.with_suffix(".ocr_tmp.pdf")
    try:
        r = subprocess.run(
            [str(_KBPI_OCR), str(pdf_path), str(tmp),
             "--language", "ita+eng", "--deskew", "--output-type", "pdfa"],
            capture_output=True, text=True, timeout=300,
        )
        if r.returncode != 0:
            raise RuntimeError(f"ocrmypdf rc={r.returncode}: {r.stderr[:300]}")
        tmp.replace(pdf_path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _run_indexer(local_path: Path, doc_id: str, output_json: Path) -> None:
    """Run backend/indexer.py in the kbpi venv. Raises RuntimeError on failure."""
    r = subprocess.run(
        [str(_KBPI_PYTHON), str(_INDEXER_SCRIPT), str(local_path), doc_id, str(output_json)],
        capture_output=True, text=True, timeout=1800,
    )
    for line in r.stdout.splitlines():
        _update_sync(log_line=f"  {line}")
    if r.returncode != 0:
        raise RuntimeError(f"indexer rc={r.returncode}: {r.stderr[:300]}")


def _count_nodes(structure: list) -> int:
    total = 0
    for node in structure:
        total += 1 + _count_nodes(node.get("nodes", []))
    return total


def _index_document(fid: str, fname: str, local_path: Path) -> dict | None:
    """
    Full indexing pipeline: OCR if needed → PageIndex → summaries → description.
    Returns doc_index dict on success, None on any failure (logs the error).
    Raises UnindexableError for files that cannot be indexed (empty, encrypted).
    """
    _preflight_check(local_path)  # propagates UnindexableError before try block
    t_start = time.time()
    try:
        is_scanned = False
        if local_path.suffix.lower() == ".pdf":
            char_count, n_pages = _analyze_pdf(local_path)
            is_scanned = n_pages > 0 and (char_count / n_pages) < 50
            if is_scanned:
                _update_sync(log_line=f"  Scanned PDF ({char_count} chars / {n_pages} pages) — running OCR on {fname}...")
                _run_ocr(local_path)
                _update_sync(log_line=f"  OCR done: {fname}")

        index_json = INDEXES_DIR / f"{fid}.json"
        _update_sync(log_line=f"  Indexing {fname} (may take several minutes)...")
        _run_indexer(local_path, fid, index_json)

        with open(index_json, encoding="utf-8") as f:
            doc_index = json.load(f)

        elapsed = time.time() - t_start
        n_nodes = _count_nodes(doc_index.get("structure", []))
        _update_sync(log_line=f"  Indexed: {fname} — {n_nodes} nodi {'(OCR) ' if is_scanned else ''}in {elapsed:.0f}s")

        # RAG indexing — indipendente da PageIndex; un fallimento non blocca il resto
        if local_path.suffix.lower() in {".pdf", ".docx"}:
            try:
                from backend.rag.indexer import index_document_rag
                n_chunks = index_document_rag(fid, fname, str(local_path))
                _update_sync(log_line=f"  RAG: {fname} — {n_chunks} chunk")
            except Exception as rag_exc:
                _update_sync(log_line=f"  WARNING RAG: {fname} — {type(rag_exc).__name__}: {rag_exc}")

        return doc_index

    except Exception as exc:
        _update_sync(log_line=f"  WARNING: {fname} — {type(exc).__name__}: {exc}")
        return None


# ── main sync function ────────────────────────────────────────────────────────

def run_sync(force_reindex: bool = False) -> None:
    """Full incremental sync. Meant to run in a background thread."""
    _update_sync(running=True, progress=0, total=0, current_file="", error=None)
    _sync_state["log"] = []

    try:
        if not is_authenticated():
            _update_sync(running=False, error="not_authenticated",
                         log_line="ERROR: Google Drive non autorizzato. Clicca 'Autorizza Google Drive'.")
            return

        _update_sync(log_line="Connecting to Google Drive…")
        service = get_drive_service()
        corpus = load_corpus_index()

        _update_sync(log_line="Discovering folder structure…")
        folders_map, files_list = _discover_structure(
            service, GOOGLE_DRIVE_FOLDER_ID, "/"
        )
        corpus["folders"] = folders_map

        _update_sync(total=len(files_list), log_line=f"Found {len(files_list)} supported files.")

        kt = load_knowledge_tree()
        processed = 0
        n_indexed = n_failed = n_up_to_date = 0
        for file_info in files_list:
            fid = file_info["id"]
            fname = file_info["name"]
            drive_mtime = file_info["modifiedTime"]

            _update_sync(current_file=fname, progress=processed)

            existing = corpus["files"].get(fid, {})
            already_indexed = existing.get("indexed_at")
            needs_reindex = (
                force_reindex
                or not already_indexed
                or existing.get("status") not in ("indexed", "unindexable")
                or drive_mtime > existing.get("drive_modified_time", "")
            )

            if needs_reindex:
                folder_slug = _safe_folder_name(file_info["folder_path"])
                local_dir = DOCUMENTS_DIR / folder_slug if folder_slug else DOCUMENTS_DIR
                local_path = local_dir / fname
                if local_path.exists():
                    _update_sync(log_line=f"Cached (skip download): {fname}")
                else:
                    _update_sync(log_line=f"Downloading: {fname}")
                    _download_file(service, fid, local_path)

                corpus["files"][fid] = {
                    "id": fid,
                    "name": fname,
                    "folder_path": file_info["folder_path"],
                    "folder_id": file_info["folder_id"],
                    "drive_modified_time": drive_mtime,
                    "indexed_at": datetime.now(timezone.utc).isoformat(),
                    "local_path": str(local_path),
                    "status": "downloaded",
                }

                try:
                    doc_index = _index_document(fid, fname, local_path)
                except UnindexableError as exc:
                    corpus["files"][fid]["status"] = "unindexable"
                    n_failed += 1
                    _update_sync(log_line=f"  UNINDEXABLE: {fname} — {exc}")
                    doc_index = "unindexable"  # sentinel to skip tree update below

                if doc_index not in (None, "unindexable"):
                    corpus["files"][fid]["status"] = "indexed"
                    n_indexed += 1
                    r1_action = "update" if find_doc_in_tree(kt, fid) else "add"
                    kt = update_knowledge_tree(kt, r1_action, fid, doc_index, file_info, corpus["files"][fid])
                    if kt is not None:
                        save_knowledge_tree(kt)
                elif doc_index is None:
                    n_failed += 1
                    # doc nuovo (non ancora nel tree): aggiunge con descrizione null
                    # doc già nel tree: preserva l'entry esistente (non sovrascrivere con null)
                    if not find_doc_in_tree(kt, fid):
                        kt = update_knowledge_tree(kt, "add", fid, None, file_info, corpus["files"][fid])
                        if kt is not None:
                            save_knowledge_tree(kt)

                # salva subito: il doc è disponibile nell'app senza aspettare la fine del sync
                save_corpus_index(corpus)
                _update_sync(log_line=f"Processed: {fname} (status: {corpus['files'][fid]['status']})")
            else:
                n_up_to_date += 1
                _update_sync(log_line=f"Up-to-date: {fname}")

            processed += 1
            _update_sync(progress=processed)

        synced_ids = {f["id"] for f in files_list}
        for rid in set(corpus.get("files", {}).keys()) - synced_ids:
            kt = update_knowledge_tree(kt, "remove", rid)
            _update_sync(log_line=f"corpus updated: remove {rid}")
        if kt is not None:
            save_knowledge_tree(kt)

        now = datetime.now(timezone.utc).isoformat()
        corpus["last_sync"] = now
        save_corpus_index(corpus)

        with _sync_lock:
            _sync_state["last_sync"] = now
            _sync_state["running"] = False
            _sync_state["progress"] = processed
            _sync_state["current_file"] = ""

        _update_sync(log_line=f"Sync completata: {n_indexed} indicizzati, {n_failed} falliti, {n_up_to_date} già aggiornati.")

    except Exception as exc:
        _update_sync(running=False, error=str(exc),
                     log_line=f"ERROR: {exc}")


def start_sync_thread(force_reindex: bool = False) -> None:
    t = threading.Thread(target=run_sync, args=(force_reindex,), daemon=True)
    t.start()


# ── tree for frontend ─────────────────────────────────────────────────────────

def build_drive_tree() -> dict:
    """Return nested folder/file structure for the frontend."""
    corpus = load_corpus_index()
    files = corpus.get("files", {})
    folders = corpus.get("folders", {})

    # group files by folder_path
    by_path: dict[str, list] = {}
    for f in files.values():
        fp = f.get("folder_path", "/")
        by_path.setdefault(fp, []).append(f)

    def _build_folder_node(folder_id: str, path: str) -> dict:
        folder_info = folders.get(folder_id, {"name": path.strip("/").split("/")[-1] or "KnowledgeBase"})
        children_folders = [
            _build_folder_node(fid, fd["path"])
            for fid, fd in folders.items()
            if fd.get("parent_id") == folder_id
        ]
        children_files = [
            {
                "type": "file",
                "id": f["id"],
                "name": f["name"],
                "status": f.get("status", "indexed"),
                "indexed_at": f.get("indexed_at"),
                "drive_modified_time": f.get("drive_modified_time"),
                "folder_path": f.get("folder_path"),
            }
            for f in by_path.get(path, [])
        ]
        return {
            "type": "folder",
            "id": folder_id,
            "name": folder_info.get("name", ""),
            "path": path,
            "children": children_folders + children_files,
        }

    # build root
    root_files = [
        {
            "type": "file",
            "id": f["id"],
            "name": f["name"],
            "status": f.get("status", "indexed"),
            "indexed_at": f.get("indexed_at"),
            "drive_modified_time": f.get("drive_modified_time"),
            "folder_path": f.get("folder_path"),
        }
        for f in by_path.get("/", [])
    ]
    top_level_folders = [
        _build_folder_node(fid, fd["path"])
        for fid, fd in folders.items()
        if fd.get("parent_id") == GOOGLE_DRIVE_FOLDER_ID
    ]

    return {
        "type": "folder",
        "id": GOOGLE_DRIVE_FOLDER_ID,
        "name": "KnowledgeBase",
        "path": "/",
        "children": top_level_folders + root_files,
        "last_sync": corpus.get("last_sync"),
        "total_indexed": sum(1 for f in files.values() if f.get("status") == "indexed"),
    }

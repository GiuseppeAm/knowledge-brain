"""
Agentic RAG indexer — chunks PDFs, embeds with OpenAI, stores in ChromaDB.

Public API:
    chunk_document(pdf_path, doc_id, doc_name) -> list[dict]
    index_document_rag(doc_id, doc_name, pdf_path) -> int
    index_all_documents_rag() -> dict
    search_rag(query, n_results) -> list[dict]
    get_rag_stats() -> dict
"""

import logging
import re
import time
from pathlib import Path

import pdfplumber
from openai import OpenAI

from backend.config import (
    CHROMA_DB_PATH,
    OPENAI_API_KEY,
    OPENAI_EMBEDDING_MODEL,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
    RAG_N_RESULTS,
)
from backend.drive_sync import load_corpus_index

logger = logging.getLogger(__name__)

_openai_client = OpenAI(api_key=OPENAI_API_KEY)

# ── ChromaDB (lazy init, module-level singleton) ───────────────────────────────

_chroma_collection = None


def _get_collection():
    global _chroma_collection
    if _chroma_collection is None:
        import chromadb
        Path(CHROMA_DB_PATH).mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        _chroma_collection = client.get_or_create_collection(
            name="knowledge_brain",
            metadata={"hnsw:space": "cosine"},
        )
    return _chroma_collection


# ── header detection ───────────────────────────────────────────────────────────

_HEADER_PATTERNS = [
    re.compile(r'^Art(?:icolo)?\.?\s*\d+', re.IGNORECASE),
    re.compile(r'^Capitolo\s+\S', re.IGNORECASE),
    re.compile(r'^Sezione\s+\S', re.IGNORECASE),
    re.compile(r'^§\s*\d+'),
]
# Numbered / Roman patterns only if the line is short (otherwise it's a list item, not a heading)
_NUMBERED_PATTERNS = [
    re.compile(r'^\d{1,3}\.\s+\S'),    # "1. Something"
    re.compile(r'^[IVX]{1,5}\.\s+\S'), # "IV. Something"
]
_MAX_NUMBERED_LEN = 80   # lines longer than this are list items, not headings
_MIN_ALLCAPS_ALPHA = 4


def _is_header(line: str) -> bool:
    s = line.strip()
    if len(s) < 3:
        return False
    for pat in _HEADER_PATTERNS:
        if pat.match(s):
            return True
    if len(s) <= _MAX_NUMBERED_LEN:
        for pat in _NUMBERED_PATTERNS:
            if pat.match(s):
                return True
    alpha = re.sub(r'[^a-zA-ZÀ-ÿ]', '', s)
    if len(alpha) >= _MIN_ALLCAPS_ALPHA and alpha == alpha.upper():
        return True
    return False


# ── text splitting ─────────────────────────────────────────────────────────────

def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _split_text(text: str, chunk_chars: int, overlap_chars: int) -> list[str]:
    """Char-based overlapping split."""
    parts = []
    pos = 0
    while pos < len(text):
        end = min(pos + chunk_chars, len(text))
        part = text[pos:end].strip()
        if part:
            parts.append(part)
        if end >= len(text):
            break
        pos = end - overlap_chars
    return parts


# ── chunking ───────────────────────────────────────────────────────────────────

def _chunk_pdf(pdf_path: str, doc_id: str, doc_name: str) -> list[dict]:
    # ── 1. extract text page by page ──────────────────────────────────────────
    pages: list[tuple[int, str]] = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                pages.append((i, text))
    except Exception as e:
        logger.error("[RAG chunk] Cannot open PDF %s: %s", pdf_path, e)
        return []

    if not pages:
        return []

    # ── 2. segment by headers ─────────────────────────────────────────────────
    raw_sections: list[dict] = []
    current_title = doc_name
    current_lines: list[tuple[int, str]] = []
    current_start = pages[0][0]

    def _flush_pdf(end_page: int) -> None:
        text = "\n".join(line for _, line in current_lines).strip()
        if text:
            raw_sections.append({
                "title": current_title,
                "text": text,
                "start_page": current_start,
                "end_page": end_page,
            })

    for page_num, page_text in pages:
        for line in page_text.split("\n"):
            if _is_header(line):
                end_page = current_lines[-1][0] if current_lines else page_num
                _flush_pdf(end_page)
                current_title = line.strip()
                current_lines = []
                current_start = page_num
            else:
                current_lines.append((page_num, line))

    _flush_pdf(pages[-1][0])

    # ── 3. fallback to fixed chunks if no structure found ────────────────────
    if len(raw_sections) <= 1:
        full_text = "\n".join(t for _, t in pages).strip()
        if not full_text:
            return []
        chunk_chars = RAG_CHUNK_SIZE * 4
        overlap_chars = RAG_CHUNK_OVERLAP * 4
        parts = _split_text(full_text, chunk_chars, overlap_chars)
        return [
            {
                "doc_id": doc_id,
                "doc_name": doc_name,
                "section_title": f"Sezione {i + 1}",
                "start_page": pages[0][0],
                "end_page": pages[-1][0],
                "chunk_index": i,
                "text": part,
            }
            for i, part in enumerate(parts)
        ]

    # ── 4. split oversized sections ──────────────────────────────────────────
    return _finalize_chunks(raw_sections, doc_id, doc_name)


def _chunk_docx(docx_path: str, doc_id: str, doc_name: str) -> list[dict]:
    # python-docx does not expose page numbers; use 0 as sentinel
    try:
        from docx import Document as DocxDocument
        doc = DocxDocument(docx_path)
    except Exception as e:
        logger.error("[RAG chunk] Cannot open DOCX %s: %s", docx_path, e)
        return []

    raw_sections: list[dict] = []
    current_title = doc_name
    current_lines: list[str] = []

    def _flush_docx() -> None:
        text = "\n".join(current_lines).strip()
        if text:
            raw_sections.append({"title": current_title, "text": text,
                                  "start_page": 0, "end_page": 0})

    for para in doc.paragraphs:
        if "Heading" in para.style.name:
            _flush_docx()
            current_title = para.text.strip() or current_title
            current_lines = []
        else:
            t = para.text.strip()
            if t:
                current_lines.append(t)

    _flush_docx()

    if not raw_sections:
        return []

    if len(raw_sections) <= 1:
        full_text = "\n".join(s["text"] for s in raw_sections).strip()
        if not full_text:
            return []
        chunk_chars = RAG_CHUNK_SIZE * 4
        overlap_chars = RAG_CHUNK_OVERLAP * 4
        parts = _split_text(full_text, chunk_chars, overlap_chars)
        return [
            {
                "doc_id": doc_id, "doc_name": doc_name,
                "section_title": f"Sezione {i + 1}",
                "start_page": 0, "end_page": 0,
                "chunk_index": i, "text": part,
            }
            for i, part in enumerate(parts)
        ]

    return _finalize_chunks(raw_sections, doc_id, doc_name)


def _finalize_chunks(raw_sections: list[dict], doc_id: str, doc_name: str) -> list[dict]:
    chunks: list[dict] = []
    chunk_idx = 0
    chunk_chars = RAG_CHUNK_SIZE * 4
    overlap_chars = RAG_CHUNK_OVERLAP * 4

    for sec in raw_sections:
        if _estimate_tokens(sec["text"]) <= RAG_CHUNK_SIZE:
            chunks.append({
                "doc_id": doc_id,
                "doc_name": doc_name,
                "section_title": sec["title"],
                "start_page": sec["start_page"],
                "end_page": sec["end_page"],
                "chunk_index": chunk_idx,
                "text": sec["text"],
            })
            chunk_idx += 1
        else:
            for part in _split_text(sec["text"], chunk_chars, overlap_chars):
                chunks.append({
                    "doc_id": doc_id,
                    "doc_name": doc_name,
                    "section_title": sec["title"],
                    "start_page": sec["start_page"],
                    "end_page": sec["end_page"],
                    "chunk_index": chunk_idx,
                    "text": part,
                })
                chunk_idx += 1

    return chunks


def chunk_document(path: str, doc_id: str, doc_name: str) -> list[dict]:
    """
    Extract and chunk a PDF or DOCX into sections for RAG.
    Uses section headers as natural delimiters; falls back to fixed-size chunks
    when no structure is detected. Returns a list of chunk dicts with metadata.
    DOCX chunks have start_page=0/end_page=0 (python-docx does not expose page numbers).
    """
    ext = Path(path).suffix.lower()
    if ext == ".docx":
        return _chunk_docx(path, doc_id, doc_name)
    return _chunk_pdf(path, doc_id, doc_name)


# ── embedding ──────────────────────────────────────────────────────────────────

def _embed_with_retry(texts: list[str], max_retries: int = 3) -> list[list[float]]:
    for attempt in range(max_retries):
        try:
            response = _openai_client.embeddings.create(
                model=OPENAI_EMBEDDING_MODEL,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            wait = 2 ** attempt
            logger.warning(
                "[RAG embed] attempt %d/%d failed: %s — retry in %ds",
                attempt + 1, max_retries, e, wait,
            )
            time.sleep(wait)
    raise RuntimeError("unreachable")


# ── public indexing API ────────────────────────────────────────────────────────

_EMBED_BATCH = 100


def index_document_rag(doc_id: str, doc_name: str, pdf_path: str) -> int:
    """
    Chunk and index one document into ChromaDB.
    Returns the number of chunks successfully indexed.
    Existing chunks for this doc_id are replaced.
    """
    t_start = time.time()
    chunks = chunk_document(pdf_path, doc_id, doc_name)
    if not chunks:
        logger.warning("[RAG] No chunks produced for %s", doc_name)
        return 0

    collection = _get_collection()

    # remove stale chunks for this document
    try:
        existing = collection.get(where={"doc_id": {"$eq": doc_id}})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
            logger.info("[RAG] Removed %d stale chunks for %s", len(existing["ids"]), doc_name)
    except Exception as e:
        logger.warning("[RAG] Could not remove stale chunks for %s: %s", doc_name, e)

    # embed and insert in batches
    indexed = 0
    for i in range(0, len(chunks), _EMBED_BATCH):
        batch = chunks[i: i + _EMBED_BATCH]
        texts = [c["text"] for c in batch]
        try:
            embeddings = _embed_with_retry(texts)
        except Exception as e:
            logger.error(
                "[RAG] Embedding batch %d failed for %s — skipping: %s",
                i // _EMBED_BATCH, doc_name, e,
            )
            continue

        collection.add(
            ids=[f"{doc_id}_chunk_{c['chunk_index']}" for c in batch],
            embeddings=embeddings,
            documents=texts,
            metadatas=[
                {
                    "doc_id": c["doc_id"],
                    "doc_name": c["doc_name"],
                    "section_title": c["section_title"],
                    "start_page": c["start_page"],
                    "end_page": c["end_page"],
                    "chunk_index": c["chunk_index"],
                }
                for c in batch
            ],
        )
        indexed += len(batch)

    elapsed = time.time() - t_start
    logger.info("[RAG] Indexed %s: %d chunks in %.1fs", doc_name, indexed, elapsed)
    return indexed


def index_all_documents_rag() -> dict:
    """
    Index all PDF documents currently in corpus_index.json.
    Skips documents without a valid local_path or with status != 'indexed'.
    A per-document failure does not stop the others.
    Returns a summary dict.
    """
    corpus = load_corpus_index()
    files = corpus.get("files", {})

    results = {"indexed": [], "skipped": [], "failed": []}

    for fid, meta in files.items():
        local_path = meta.get("local_path", "")
        fname = meta.get("name", fid)

        if meta.get("status") != "indexed":
            results["skipped"].append({"doc_id": fid, "name": fname, "reason": "not indexed by PageIndex"})
            continue

        if not local_path or not Path(local_path).exists():
            results["skipped"].append({"doc_id": fid, "name": fname, "reason": "local_path missing"})
            continue

        if Path(local_path).suffix.lower() not in {".pdf", ".docx"}:
            results["skipped"].append({"doc_id": fid, "name": fname, "reason": "unsupported format"})
            continue

        try:
            n_chunks = index_document_rag(fid, fname, local_path)
            results["indexed"].append({"doc_id": fid, "name": fname, "chunks": n_chunks})
        except Exception as e:
            logger.error("[RAG] index_all: %s failed: %s", fname, e)
            results["failed"].append({"doc_id": fid, "name": fname, "error": str(e)})

    return results


# ── search ─────────────────────────────────────────────────────────────────────

def search_rag(query: str, n_results: int = RAG_N_RESULTS) -> list[dict]:
    """
    Vector search the ChromaDB collection.
    Returns a list of chunk dicts augmented with a 'score' field (cosine similarity).
    """
    try:
        embeddings = _embed_with_retry([query])
    except Exception as e:
        logger.error("[RAG search] Embedding failed: %s", e)
        return []

    collection = _get_collection()
    total = collection.count()
    if total == 0:
        return []

    results = collection.query(
        query_embeddings=embeddings,
        n_results=min(n_results, total),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text": doc,
            "score": round(1.0 - float(dist), 4),
            "doc_id": meta["doc_id"],
            "doc_name": meta["doc_name"],
            "section_title": meta["section_title"],
            "start_page": meta["start_page"],
            "end_page": meta["end_page"],
            "chunk_index": meta["chunk_index"],
        })
    return chunks


# ── stats ──────────────────────────────────────────────────────────────────────

def get_rag_stats() -> dict:
    """Return stats about the ChromaDB collection."""
    try:
        collection = _get_collection()
        total = collection.count()
        if total > 0:
            all_meta = collection.get(include=["metadatas"])
            doc_ids = {m["doc_id"] for m in all_meta["metadatas"]}
            doc_names = {m["doc_id"]: m["doc_name"] for m in all_meta["metadatas"]}
        else:
            doc_ids = set()
            doc_names = {}
        return {
            "collection": "knowledge_brain",
            "chroma_path": CHROMA_DB_PATH,
            "total_chunks": total,
            "total_documents": len(doc_ids),
            "documents": [{"doc_id": d, "name": doc_names[d]} for d in doc_ids],
        }
    except Exception as e:
        logger.error("[RAG stats] %s", e)
        return {"error": str(e), "total_chunks": 0, "total_documents": 0}

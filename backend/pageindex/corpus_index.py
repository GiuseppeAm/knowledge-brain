"""
Corpus-level knowledge tree for R1 navigation.
Builds and maintains data/indexes/knowledge_tree.json.
"""

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from backend.config import INDEXES_DIR, KNOWLEDGE_TREE_FILE

logger = logging.getLogger(__name__)

# ── language detection ─────────────────────────────────────────────────────────

_IT = {"il", "la", "di", "che", "gli", "le", "per", "un", "una", "del", "della",
       "degli", "con", "sono", "dal", "nel", "nella", "questo", "questa", "anche",
       "documento", "sezione", "articolo", "contratto", "accordo", "norma", "prevede"}
_FR = {"est", "les", "des", "du", "dans", "sur", "avec", "leur", "aux", "qui",
       "pour", "cette", "dont", "accord", "contrat", "article", "règlement", "sont"}
_EN = {"the", "is", "are", "and", "of", "to", "for", "this", "that", "with",
       "has", "have", "been", "which", "document", "agreement", "section", "provides"}


def _detect_language(text: str) -> str | None:
    if not text:
        return None
    words = set(re.findall(r'[a-zA-ZÀ-ÿ]+', text.lower()))
    scores = {"it": len(words & _IT), "fr": len(words & _FR), "en": len(words & _EN)}
    best_lang, best_score = max(scores.items(), key=lambda x: x[1])
    return best_lang if best_score >= 2 else None


# ── page count extraction ──────────────────────────────────────────────────────

def _get_pages(doc_index: dict) -> int | None:
    if not doc_index:
        return None
    structure = doc_index.get("structure")
    if structure:
        def _max_end(nodes):
            m = 0
            for n in nodes:
                m = max(m, n.get("end_index", 0), _max_end(n.get("nodes", [])))
            return m
        p = _max_end(structure)
        return p if p > 0 else None
    # old document_processor.py format
    return doc_index.get("page_end") or None


# ── tree primitives ────────────────────────────────────────────────────────────

def _empty_tree() -> dict:
    return {
        "version": "1.0",
        "built_at": datetime.now(timezone.utc).isoformat(),
        "corpus_description": (
            "Knowledge base personale: contratti di lavoro, "
            "report aziendali, documenti HR e materiali formativi."
        ),
        "stats": {"total_docs": 0, "total_folders": 0},
        "tree": [],
    }


def _get_or_create_folder(nodes: list, path_parts: list, prefix: str = "") -> list:
    """Navigate/create the folder hierarchy; return the target nodes list."""
    if not path_parts:
        return nodes
    name = path_parts[0]
    full_path = f"{prefix}/{name}".lstrip("/")
    for node in nodes:
        if node["type"] == "folder" and node["name"] == name:
            return _get_or_create_folder(node["nodes"], path_parts[1:], full_path)
    folder = {"type": "folder", "name": name, "path": full_path, "nodes": []}
    nodes.append(folder)
    return _get_or_create_folder(folder["nodes"], path_parts[1:], full_path)


def _build_doc_node(
    doc_id: str,
    doc_index: dict | None,
    drive_metadata: dict | None,
    corpus_file_meta: dict | None,
) -> dict:
    meta = corpus_file_meta or drive_metadata or {}
    title = (meta.get("name") or doc_id).strip()
    description = (doc_index or {}).get("doc_description")
    return {
        "type": "document",
        "doc_id": doc_id,
        "title": title,
        "description": description,
        "language": _detect_language(description),
        "pages": _get_pages(doc_index),
        "index_path": f"data/indexes/{doc_id}.json",
        "drive_url": f"https://drive.google.com/file/d/{doc_id}/view",
        "indexed_at": meta.get("indexed_at") or datetime.now(timezone.utc).isoformat(),
    }


def _add_doc_to_folder(kt: dict, folder_path: str, doc_node: dict) -> None:
    parts = [p for p in folder_path.strip("/").split("/") if p]
    target = _get_or_create_folder(kt["tree"], parts)
    target.append(doc_node)


def _remove_doc(kt: dict, doc_id: str) -> bool:
    def _remove_from(nodes: list) -> bool:
        for i, node in enumerate(nodes):
            if node["type"] == "document" and node["doc_id"] == doc_id:
                nodes.pop(i)
                return True
            if node["type"] == "folder" and _remove_from(node["nodes"]):
                return True
        return False
    return _remove_from(kt["tree"])


def _update_stats(kt: dict) -> None:
    docs = folders = 0

    def _count(nodes):
        nonlocal docs, folders
        for n in nodes:
            if n["type"] == "document":
                docs += 1
            else:
                folders += 1
                _count(n["nodes"])

    _count(kt["tree"])
    kt["stats"]["total_docs"] = docs
    kt["stats"]["total_folders"] = folders


# ── public API ─────────────────────────────────────────────────────────────────

def find_doc_in_tree(kt: dict | None, doc_id: str) -> dict | None:
    """Return the document node if found in the tree, else None."""
    def _search(nodes):
        for node in nodes:
            if node["type"] == "document" and node["doc_id"] == doc_id:
                return node
            if node["type"] == "folder":
                r = _search(node["nodes"])
                if r:
                    return r
        return None
    return _search((kt or {}).get("tree", []))


def build_knowledge_tree(indexes_dir: str, drive_structure: dict) -> dict:
    """
    Build corpus tree from scratch.
    - indexes_dir: folder with per-document JSONs
    - drive_structure: content of corpus_index.json (drive_sync tracking)
    """
    kt = _empty_tree()
    files = drive_structure.get("files", {})
    for file_meta in sorted(files.values(), key=lambda f: f.get("folder_path", "/")):
        doc_id = file_meta["id"]
        doc_json = Path(indexes_dir) / f"{doc_id}.json"
        doc_index = None
        if doc_json.exists():
            try:
                with open(doc_json, encoding="utf-8") as f:
                    doc_index = json.load(f)
            except Exception:
                logger.warning("Could not read index JSON for %s", doc_id)
        doc_node = _build_doc_node(doc_id, doc_index, file_meta, file_meta)
        _add_doc_to_folder(kt, file_meta.get("folder_path", "/"), doc_node)
    _update_stats(kt)
    return kt


def update_knowledge_tree(
    kt: dict | None,
    action: str,
    doc_id: str,
    doc_index: dict | None = None,
    drive_metadata: dict | None = None,
    corpus_file_meta: dict | None = None,
) -> dict:
    """
    Incremental update: add, update, or remove a document.
    Does not rebuild from scratch. Returns the updated tree.
    """
    if kt is None:
        kt = _empty_tree()
    if action == "remove":
        _remove_doc(kt, doc_id)
    elif action in ("add", "update"):
        _remove_doc(kt, doc_id)  # idempotent for updates
        doc_node = _build_doc_node(doc_id, doc_index, drive_metadata, corpus_file_meta)
        folder_path = (drive_metadata or corpus_file_meta or {}).get("folder_path", "/")
        _add_doc_to_folder(kt, folder_path, doc_node)
    _update_stats(kt)
    kt["built_at"] = datetime.now(timezone.utc).isoformat()
    return kt


def serialize_for_r1(kt: dict, max_tokens: int = 8000) -> str:
    """
    Serialize the corpus tree to compact text for the R1 navigation prompt.
    Folders and docs are rendered nested; docs sorted newest-first within each folder.
    Truncates oldest docs if the output would exceed max_tokens.
    """
    desc = kt.get("corpus_description", "Knowledge base")
    stats = kt.get("stats", {})
    parts = [
        f"KNOWLEDGE BASE — {desc}\n",
        f"[{stats.get('total_docs', 0)} documenti in {stats.get('total_folders', 0)} cartelle]\n",
    ]
    char_budget = max_tokens * 4  # ~4 chars per token
    used = sum(len(p) for p in parts)
    truncated = False

    def _count_docs(nodes: list) -> int:
        total = 0
        for n in nodes:
            if n["type"] == "document":
                total += 1
            else:
                total += _count_docs(n["nodes"])
        return total

    def _short_desc(text: str | None) -> str:
        if not text:
            return "[descrizione non disponibile]"
        lines = [line.strip() for line in text.split("\n") if line.strip()][:2]
        result = " ".join(lines)
        if len(result) > 200:
            return result[:200].rstrip() + "…"
        return result

    def _render(nodes: list, depth: int) -> None:
        nonlocal used, truncated
        if truncated:
            return
        indent = "  " * depth
        folders = [n for n in nodes if n["type"] == "folder"]
        docs = sorted(
            (n for n in nodes if n["type"] == "document"),
            key=lambda d: d.get("indexed_at") or "",
            reverse=True,
        )
        for node in folders:
            count = _count_docs(node["nodes"])
            line = f"\n{indent}📁 {node['name']}/ ({count} documenti)\n"
            used += len(line)
            parts.append(line)
            _render(node["nodes"], depth + 1)
        for node in docs:
            if truncated:
                return
            lang = node.get("language") or ""
            pages = node.get("pages")
            meta_str = "[" + lang + (f", {pages}pp" if pages else "") + "]"
            title_line = f"{indent}📄 {node['title']} {meta_str}\n"
            desc_line = f"{indent}   {_short_desc(node.get('description'))}\n"
            cost = len(title_line) + len(desc_line)
            if used + cost > char_budget:
                truncated = True
                parts.append(
                    f"\n[⚠️ corpus troncato: {stats.get('total_docs', '?')} documenti totali, "
                    "visualizzati i più recenti]\n"
                )
                logger.warning(
                    "serialize_for_r1: corpus truncated at ~%d chars (budget=%d chars / %d tokens)",
                    used, char_budget, max_tokens,
                )
                return
            parts.append(title_line)
            parts.append(desc_line)
            used += cost

    _render(kt.get("tree", []), 0)
    return "".join(parts)


def load_knowledge_tree(path: str | None = None) -> dict | None:
    p = Path(path) if path else KNOWLEDGE_TREE_FILE
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_knowledge_tree(kt: dict, path: str | None = None) -> None:
    p = Path(path) if path else KNOWLEDGE_TREE_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(kt, f, indent=2, ensure_ascii=False, sort_keys=True)

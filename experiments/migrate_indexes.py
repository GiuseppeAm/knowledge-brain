"""
Reprocesses existing indexed documents with PageIndex to populate doc_description and summaries.
Overwrites old-format JSONs (document_processor.py) in data/indexes/{doc_id}.json.
Updates knowledge_tree.json incrementally after each document.

Run with:
    C:\\kbpi\\Scripts\\python.exe experiments\\migrate_indexes.py
    C:\\kbpi\\Scripts\\python.exe experiments\\migrate_indexes.py --force
    C:\\kbpi\\Scripts\\python.exe experiments\\migrate_indexes.py --dry-run
    C:\\kbpi\\Scripts\\python.exe experiments\\migrate_indexes.py --doc <doc_id>

Note: after migration the old retriever.py (pdfplumber format) will break.
This is expected — retriever.py is being rebuilt for Phase 1C.
"""

import sys
import os
import json
import asyncio
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "pageindex"))
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from pageindex.page_index import page_index
from backend.summarize import generate_summaries, generate_doc_description, remove_text
from backend.corpus_index import (
    find_doc_in_tree,
    load_knowledge_tree,
    save_knowledge_tree,
    update_knowledge_tree,
)
from backend.config import INDEXES_DIR, CORPUS_INDEX_FILE

TREE_MODEL = "anthropic/claude-sonnet-4-6"


def _walk_all(structure):
    for node in structure:
        yield node
        yield from _walk_all(node.get("nodes", []))


def _is_pageindex_format(data: dict) -> bool:
    return "structure" in data and "doc_description" in data


def migrate_doc(doc_id: str, file_meta: dict, force: bool) -> dict | None:
    """
    Process one document with PageIndex.
    Returns the new doc_index dict on success, None if skipped or failed.
    """
    fname = file_meta.get("name", doc_id)
    local_path = Path(file_meta.get("local_path", ""))

    if not local_path.exists():
        print(f"  [SKIP] file not on disk: {local_path}")
        return None

    index_path = INDEXES_DIR / f"{doc_id}.json"
    if not force and index_path.exists():
        try:
            with open(index_path, encoding="utf-8") as f:
                existing = json.load(f)
            if _is_pageindex_format(existing):
                print(f"  [SKIP] already PageIndex format")
                return None
        except Exception:
            pass

    print(f"  [PROC] {local_path.suffix.upper()} — {local_path.name}")

    result = page_index(
        str(local_path),
        model=TREE_MODEL,
        if_add_node_id="yes",
        if_add_node_summary="no",
        if_add_doc_description="yes",
        if_add_node_text="yes",
    )

    nodes_list = list(_walk_all(result["structure"]))
    print(f"         tree: {len(nodes_list)} nodes, depth from page_index")

    if not nodes_list:
        print(f"  [WARN] 0 nodes — likely scanned PDF without OCR. Skipping.")
        return None

    failed = asyncio.run(generate_summaries(result["structure"]))
    filled = sum(1 for n in nodes_list if (n.get("summary") or "").strip())
    print(f"         summaries: {filled}/{len(nodes_list)}", end="")
    if failed:
        print(f" (still empty: {failed})", end="")
    print()

    result["doc_description"] = asyncio.run(generate_doc_description(result["structure"]))
    print(f"         desc: {result['doc_description'][:100]}...")

    remove_text(result["structure"])

    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"         saved: {index_path.name}")

    return result


def main():
    parser = argparse.ArgumentParser(description="Migrate indexes to PageIndex format")
    parser.add_argument("--force", action="store_true",
                        help="Reprocess even if already in PageIndex format")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be processed, make no changes")
    parser.add_argument("--doc", metavar="DOC_ID",
                        help="Process only this doc_id (for debugging)")
    args = parser.parse_args()

    with open(CORPUS_INDEX_FILE, encoding="utf-8") as f:
        sync_state = json.load(f)

    files = sync_state.get("files", {})

    if args.doc:
        if args.doc not in files:
            print(f"ERROR: doc_id '{args.doc}' not found in corpus_index.json")
            sys.exit(1)
        files = {args.doc: files[args.doc]}

    print(f"Corpus: {len(files)} document(s) to check\n")

    if args.dry_run:
        for doc_id, meta in files.items():
            idx = INDEXES_DIR / f"{doc_id}.json"
            if idx.exists():
                d = json.load(open(idx, encoding="utf-8"))
                fmt = "pageindex" if _is_pageindex_format(d) else "old-format"
            else:
                fmt = "index missing"
            local_ok = Path(meta.get("local_path", "")).exists()
            action = "skip" if (fmt == "pageindex" and not args.force) else "migrate"
            print(f"  [{action.upper()}] {meta['name']} | format={fmt} | local={'ok' if local_ok else 'missing'}")
        return

    kt = load_knowledge_tree()
    migrated = skipped = errors = 0

    for i, (doc_id, file_meta) in enumerate(files.items(), 1):
        fname = file_meta.get("name", doc_id)
        print(f"\n[{i}/{len(files)}] {fname}")
        try:
            doc_index = migrate_doc(doc_id, file_meta, args.force)
            if doc_index is not None:
                action = "update" if find_doc_in_tree(kt, doc_id) else "add"
                kt = update_knowledge_tree(kt, action, doc_id, doc_index, file_meta, file_meta)
                save_knowledge_tree(kt)
                print(f"         knowledge_tree: {action}d")
                migrated += 1
            else:
                skipped += 1
        except Exception as e:
            print(f"  [ERROR] {e}")
            errors += 1

    print(f"\n{'='*60}")
    print(f"Done: {migrated} migrated, {skipped} skipped, {errors} errors")
    print(f"knowledge_tree.json — {kt['stats']['total_docs']} docs, {kt['stats']['total_folders']} folders")


if __name__ == "__main__":
    main()

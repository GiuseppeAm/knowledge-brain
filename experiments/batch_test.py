"""
Batch tree generation over experiments/test_docs/.

Run with: C:\kbpi\Scripts\python.exe experiments\batch_test.py

For each PDF:
  1. page_index(..., no summaries, with text)
  2. generate_summaries()       — from backend/summarize.py
  3. generate_doc_description() — from backend/summarize.py
  4. remove_text()
  5. save to experiments/results/<name>.json

Per-document errors are caught and logged; the batch continues.
"""
import sys
import os
import json
import asyncio
import traceback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "experiments", "pageindex"))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from pageindex.page_index import page_index
from backend.summarize import generate_summaries, generate_doc_description, remove_text

DOCS_DIR = os.path.join(PROJECT_ROOT, "experiments", "test_docs")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "results")
MODEL = "anthropic/claude-sonnet-4-6"


def _walk_all(structure):
    for node in structure:
        yield node
        yield from _walk_all(node.get("nodes", []))


def _max_depth(nodes, d=1):
    if not nodes:
        return d
    return max((_max_depth(node.get("nodes", []), d + 1) for node in nodes), default=d)


def process_one(pdf_path: str) -> dict:
    """Full pipeline for a single PDF. Returns a stats dict."""
    name = os.path.basename(pdf_path)
    stem = os.path.splitext(name)[0]

    print(f"\n{'='*60}")
    print(f"Processing: {name}")

    result = page_index(
        pdf_path,
        model=MODEL,
        if_add_node_id="yes",
        if_add_node_summary="no",
        if_add_doc_description="yes",
        if_add_node_text="yes",
    )

    nodes_list = list(_walk_all(result["structure"]))
    total = len(nodes_list)
    with_text = sum(1 for n in nodes_list if (n.get("text") or "").strip())
    depth = _max_depth(result["structure"]) if result["structure"] else 0
    print(f"  Tree: {total} nodes, depth {depth}, {with_text} with text")

    failed = asyncio.run(generate_summaries(result["structure"]))
    nodes_list = list(_walk_all(result["structure"]))
    filled = sum(1 for n in nodes_list if (n.get("summary") or "").strip())
    pct = filled / total * 100 if total else 0.0
    print(f"  Summaries: {filled}/{total} ({pct:.0f}%)")
    if failed:
        print(f"  Still empty: {failed}")

    result["doc_description"] = asyncio.run(generate_doc_description(result["structure"]))
    print(f"  Description: {result['doc_description'][:80]}...")

    remove_text(result["structure"])

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"{stem}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {os.path.relpath(out_path, PROJECT_ROOT)}")

    return {
        "name": name,
        "total": total,
        "depth": depth,
        "filled": filled,
        "pct": pct,
        "failed_ids": failed,
        "error": None,
    }


if __name__ == "__main__":
    pdfs = sorted(f for f in os.listdir(DOCS_DIR) if f.lower().endswith(".pdf"))
    if not pdfs:
        print(f"No PDFs found in {DOCS_DIR}")
        sys.exit(1)

    print(f"Batch: {len(pdfs)} PDF(s)\n")
    rows = []

    for fname in pdfs:
        try:
            stats = process_one(os.path.join(DOCS_DIR, fname))
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            traceback.print_exc()
            stats = {
                "name": fname,
                "total": 0,
                "depth": 0,
                "filled": 0,
                "pct": 0.0,
                "failed_ids": [],
                "error": f"{type(e).__name__}: {e}",
            }
        rows.append(stats)

    print(f"\n\n{'='*70}")
    print("BATCH SUMMARY")
    print(f"{'='*70}")
    print(f"{'Document':<46}  {'N':>4}  {'D':>3}  {'%OK':>4}  {'Fail':>4}  Status")
    print("-" * 70)
    for r in rows:
        status = f"ERROR: {r['error'][:30]}" if r["error"] else "OK"
        print(
            f"{r['name'][:45]:<46}  {r['total']:>4}  {r['depth']:>3}  "
            f"{r['pct']:>3.0f}%  {len(r['failed_ids']):>4}  {status}"
        )

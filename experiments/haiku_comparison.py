"""
Haiku vs Sonnet tree-building comparison.

Changes ONLY the model= passed to page_index(). Summaries use TREE_MODEL (Sonnet)
from backend/config.py, unchanged.

Outputs:
  experiments/results/disney_haiku.json
  experiments/results/cia_haiku.json

Run with: C:\kbpi\Scripts\python.exe experiments\haiku_comparison.py [disney|cia|both]
"""
import sys
import os
import json
import asyncio
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "experiments", "pageindex"))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from pageindex.page_index import page_index
from backend.summarize import generate_summaries, generate_doc_description, remove_text

HAIKU_MODEL = "anthropic/claude-haiku-4-5"

DISNEY_PDF = os.path.join(
    PROJECT_ROOT, "experiments", "pageindex", "examples", "documents", "q1-fy25-earnings.pdf"
)
CIA_PDF = os.path.join(PROJECT_ROOT, "experiments", "test_docs", "CIA-GENERALI-2009.pdf")

RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _walk_all(structure):
    for node in structure:
        yield node
        yield from _walk_all(node.get("nodes", []))


def run_pipeline(pdf_path: str, out_path: str, label: str):
    print(f"\n{'='*60}", flush=True)
    print(f"Document : {label}", flush=True)
    print(f"Model    : {HAIKU_MODEL}", flush=True)
    print(f"Output   : {os.path.basename(out_path)}", flush=True)
    print(f"{'='*60}", flush=True)

    t0 = time.time()
    print("Step 1 — Building tree...", flush=True)
    result = page_index(
        pdf_path,
        model=HAIKU_MODEL,
        if_add_node_id="yes",
        if_add_node_summary="no",
        if_add_doc_description="yes",
        if_add_node_text="yes",
    )
    t1 = time.time()
    nodes_list = list(_walk_all(result["structure"]))
    total = len(nodes_list)
    with_text = sum(1 for n in nodes_list if (n.get("text") or "").strip())
    print(f"  Tree built in {t1-t0:.1f}s: {total} nodes, {with_text} with text", flush=True)

    print("Step 2 — Generating summaries (Sonnet via TREE_MODEL)...", flush=True)
    failed = asyncio.run(generate_summaries(result["structure"]))
    t2 = time.time()
    nodes_list = list(_walk_all(result["structure"]))
    filled = sum(1 for n in nodes_list if (n.get("summary") or "").strip())
    print(f"  Summaries: {filled}/{total} filled in {t2-t1:.1f}s", flush=True)
    if failed:
        print(f"  Still empty after retries: {failed}", flush=True)

    print("Step 2b — Generating doc description...", flush=True)
    result["doc_description"] = asyncio.run(generate_doc_description(result["structure"]))
    print(f"  {result['doc_description'][:120]}...", flush=True)

    print("Step 3 — Removing text field...", flush=True)
    remove_text(result["structure"])

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  Saved to: {out_path}", flush=True)
    print(f"Total time: {time.time()-t0:.1f}s", flush=True)
    return result


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "both"

    if target in ("disney", "both"):
        run_pipeline(
            DISNEY_PDF,
            os.path.join(RESULTS_DIR, "disney_haiku.json"),
            "Disney Q1 FY25 (22 pp)",
        )

    if target in ("cia", "both"):
        run_pipeline(
            CIA_PDF,
            os.path.join(RESULTS_DIR, "cia_haiku.json"),
            "CIA-GENERALI-2009 (180 pp)",
        )

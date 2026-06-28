"""
Checkpoint 1A smoke test — PageIndex tree + throttled summary generation.

Run with: C:\kbpi\Scripts\python.exe experiments\smoke_test_1a.py
"""
import sys
import os
import json
import asyncio

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "experiments", "pageindex"))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from pageindex.page_index import page_index
from backend.summarize import generate_summaries, generate_doc_description, remove_text

PDF_PATH = os.path.join(
    PROJECT_ROOT, "experiments", "pageindex", "examples", "documents", "q1-fy25-earnings.pdf"
)


def _walk_all(structure):
    for node in structure:
        yield node
        yield from _walk_all(node.get("nodes", []))


if __name__ == "__main__":
    print(f"Step 1 — Building tree (no summaries, with text): {os.path.basename(PDF_PATH)}")
    result = page_index(
        PDF_PATH,
        model="anthropic/claude-sonnet-4-6",
        if_add_node_id="yes",
        if_add_node_summary="no",
        if_add_doc_description="yes",
        if_add_node_text="yes",
    )

    nodes_list = list(_walk_all(result["structure"]))
    total = len(nodes_list)
    with_text = sum(1 for n in nodes_list if (n.get("text") or "").strip())
    print(f"  Tree: {total} nodes, {with_text} with text content")

    print("\nStep 2 — Generating summaries (concurrency=4, backoff, retry-on-empty)...")
    failed = asyncio.run(generate_summaries(result["structure"]))

    nodes_list = list(_walk_all(result["structure"]))
    filled = sum(1 for n in nodes_list if (n.get("summary") or "").strip())
    print(f"  Summaries filled: {filled}/{total}")
    if failed:
        print(f"  Still empty after retries: {failed}")

    print("\nStep 2b — Generating doc description...")
    result["doc_description"] = asyncio.run(generate_doc_description(result["structure"]))
    print(f"  {result['doc_description'][:100]}...")

    print("\nStep 3 — Removing text field from nodes...")
    remove_text(result["structure"])

    out_path = os.path.join(PROJECT_ROOT, "experiments", "smoke_result_1a.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nTree saved to: {out_path}")

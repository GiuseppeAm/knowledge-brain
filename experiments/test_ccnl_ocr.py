"""
OCR checkpoint — tree building on CCNL ANIA 2017 (ocrmypdf output).
Run with: C:\kbpi\Scripts\python.exe experiments\test_ccnl_ocr.py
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
from experiments.evaluate_tree import evaluate as evaluate_tree

PDF_PATH = os.path.join(
    PROJECT_ROOT, "experiments", "test_docs", "Ipostesi-Intesa-CCNL-ANIA-2017_ocr.pdf"
)
OUT_PATH = os.path.join(PROJECT_ROOT, "experiments", "results", "ccnl_ania_ocr.json")


def _walk_all(structure):
    for node in structure:
        yield node
        yield from _walk_all(node.get("nodes", []))


if __name__ == "__main__":
    print(f"Step 3 — Building tree: {os.path.basename(PDF_PATH)}")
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

    print("\nStep 3b — Generating summaries...")
    failed = asyncio.run(generate_summaries(result["structure"]))

    nodes_list = list(_walk_all(result["structure"]))
    filled = sum(1 for n in nodes_list if (n.get("summary") or "").strip())
    print(f"  Summaries filled: {filled}/{total}")
    if failed:
        print(f"  Still empty after retries: {failed}")

    print("\nStep 3c — Generating doc description...")
    result["doc_description"] = asyncio.run(generate_doc_description(result["structure"]))
    print(f"  {result['doc_description'][:120]}...")

    print("\nStep 3d — Removing text field...")
    remove_text(result["structure"])

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nTree saved to: {OUT_PATH}")

    print("\nStep 4 — evaluate_tree...")
    evaluate_tree(OUT_PATH)

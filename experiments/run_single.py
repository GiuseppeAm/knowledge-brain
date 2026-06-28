"""
Run the full pipeline on a single PDF.
Usage: C:\kbpi\Scripts\python.exe experiments\run_single.py <path_to_pdf>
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

RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "results")
MODEL = "anthropic/claude-sonnet-4-6"


def _walk(structure):
    for node in structure:
        yield node
        yield from _walk(node.get("nodes", []))


def _depth(nodes, d=1):
    if not nodes:
        return d
    return max((_depth(n.get("nodes", []), d + 1) for n in nodes), default=d)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: run_single.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    name = os.path.basename(pdf_path)
    stem = os.path.splitext(name)[0]

    print(f"Building tree: {name}")
    result = page_index(
        pdf_path,
        model=MODEL,
        if_add_node_id="yes",
        if_add_node_summary="no",
        if_add_doc_description="yes",
        if_add_node_text="yes",
    )

    nodes = list(_walk(result["structure"]))
    total = len(nodes)
    depth = _depth(result["structure"])
    print(f"Tree: {total} nodes, depth {depth}")

    print("Generating summaries...")
    failed = asyncio.run(generate_summaries(result["structure"]))
    nodes = list(_walk(result["structure"]))
    filled = sum(1 for n in nodes if (n.get("summary") or "").strip())
    pct = filled / total * 100 if total else 0.0
    print(f"Summaries: {filled}/{total} ({pct:.0f}%)")
    if failed:
        print(f"Still empty: {failed}")

    result["doc_description"] = asyncio.run(generate_doc_description(result["structure"]))
    print(f"Description: {result['doc_description'][:100]}")

    remove_text(result["structure"])

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, f"{stem}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_path}")

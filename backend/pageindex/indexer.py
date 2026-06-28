"""
PageIndex document indexer — subprocess entrypoint.

Must be run with C:\\kbpi\\Scripts\\python.exe (has litellm + pageindex deps).
Usage: python backend/pageindex/indexer.py <pdf_path> <doc_id> <output_json_path>
"""
import sys
import os
import json
import asyncio

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# indexer lives in backend/pageindex/ — go up two levels to reach project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "experiments", "pageindex"))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))


def _walk_all(structure: list):
    for node in structure:
        yield node
        yield from _walk_all(node.get("nodes", []))


def _fix_encoding(obj):
    """Fix mojibake: UTF-8 bytes decoded as Latin-1 then re-encoded as UTF-8."""
    if isinstance(obj, str):
        try:
            return obj.encode('latin-1').decode('utf-8')
        except (UnicodeEncodeError, UnicodeDecodeError):
            return obj
    elif isinstance(obj, list):
        return [_fix_encoding(i) for i in obj]
    elif isinstance(obj, dict):
        return {k: _fix_encoding(v) for k, v in obj.items()}
    return obj


def main() -> None:
    if len(sys.argv) != 4:
        print("Usage: indexer.py <pdf_path> <doc_id> <output_json_path>", file=sys.stderr)
        sys.exit(1)

    pdf_path, doc_id, output_path = sys.argv[1], sys.argv[2], sys.argv[3]

    from pageindex.page_index import page_index
    from backend.pageindex.summarize import generate_summaries, generate_doc_description, remove_text
    from backend.config import TREE_MODEL

    litellm_model = TREE_MODEL if TREE_MODEL.startswith("anthropic/") else f"anthropic/{TREE_MODEL}"

    print(f"[indexer] Tree building: {os.path.basename(pdf_path)}", flush=True)
    result = page_index(
        pdf_path,
        model=litellm_model,
        if_add_node_id="yes",
        if_add_node_summary="no",
        if_add_doc_description="no",
        if_add_node_text="yes",
    )

    n_nodes = sum(1 for _ in _walk_all(result["structure"]))
    print(f"[indexer] Tree: {n_nodes} nodi", flush=True)

    print("[indexer] Generating summaries...", flush=True)
    failed = asyncio.run(generate_summaries(result["structure"]))
    filled = sum(1 for n in _walk_all(result["structure"]) if (n.get("summary") or "").strip())
    print(f"[indexer] Summaries: {filled}/{n_nodes}" + (f" ({len(failed)} failed)" if failed else ""), flush=True)

    print("[indexer] Generating doc description...", flush=True)
    result["doc_description"] = asyncio.run(generate_doc_description(result["structure"]))
    print(f"[indexer] Description: {result['doc_description'][:100]}", flush=True)

    remove_text(result["structure"])
    result = _fix_encoding(result)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"[indexer] Saved: {output_path}", flush=True)


if __name__ == "__main__":
    main()

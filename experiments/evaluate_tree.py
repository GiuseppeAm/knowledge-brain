"""
Validate a PageIndex tree JSON.
Usage: python evaluate_tree.py <tree.json> [pdf_path]

Checks:
  [1] SUMMARY COMPLETENESS — % of nodes with non-empty summary
  [2] DOC DESCRIPTION      — present and non-empty
  [3] TREE STRUCTURE       — node count, depth, node_id coverage
"""
import json
import sys
import os


def _walk_all(structure):
    for node in structure:
        yield node
        yield from _walk_all(node.get("nodes", []))


def _tree_depth(nodes, depth=1):
    if not nodes:
        return depth
    return max(_tree_depth(node.get("nodes", []), depth + 1) for node in nodes)


def evaluate(tree_path: str, pdf_path: str = None):
    with open(tree_path, encoding="utf-8") as f:
        tree = json.load(f)

    structure = tree.get("structure", [])
    all_nodes = list(_walk_all(structure))
    total = len(all_nodes)

    print(f"\n{'='*60}")
    print(f"Tree:  {os.path.basename(tree_path)}")
    if pdf_path:
        print(f"PDF:   {os.path.basename(pdf_path)}")
    print(f"{'='*60}\n")

    # [1] SUMMARY COMPLETENESS
    with_summary = [n for n in all_nodes if (n.get("summary") or "").strip()]
    empty_summary = [n for n in all_nodes if not (n.get("summary") or "").strip()]
    pct = len(with_summary) / total * 100 if total else 0
    status = "PASS" if len(empty_summary) == 0 else ("WARN" if pct >= 80 else "FAIL")
    print(f"[1] SUMMARY COMPLETENESS  [{status}]")
    print(f"    {len(with_summary)}/{total} nodes have summaries ({pct:.1f}%)")
    if empty_summary:
        ids = [n.get("node_id", "?") for n in empty_summary]
        print(f"    Empty node_ids: {ids}")
    print()

    # [2] DOC DESCRIPTION
    desc = (tree.get("doc_description") or "").strip()
    status2 = "PASS" if desc else "FAIL"
    print(f"[2] DOC DESCRIPTION       [{status2}]")
    if desc:
        print(f"    {desc[:120]}{'...' if len(desc) > 120 else ''}")
    else:
        print("    MISSING")
    print()

    # [3] TREE STRUCTURE
    depth = _tree_depth(structure)
    has_ids = all(n.get("node_id") for n in all_nodes)
    status3 = "PASS" if total > 0 and has_ids else "FAIL"
    print(f"[3] TREE STRUCTURE         [{status3}]")
    print(f"    Nodes: {total}  |  Max depth: {depth}  |  node_id on all: {has_ids}")
    print()

    overall = "PASS" if status == "PASS" and status2 == "PASS" and status3 == "PASS" else "FAIL"
    print(f"{'='*60}")
    print(f"OVERALL: {overall}")
    print(f"{'='*60}\n")
    return overall == "PASS"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluate_tree.py <tree.json> [pdf_path]")
        sys.exit(1)
    ok = evaluate(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    sys.exit(0 if ok else 1)

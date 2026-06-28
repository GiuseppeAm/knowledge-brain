import json
import sys
path = sys.argv[1] if len(sys.argv) > 1 else "experiments/results/tree.json"
with open(path, encoding="utf-8") as f:
    data = json.load(f)

def walk(nodes, depth=0):
    for n in nodes:
        indent = "  " * depth
        title = n.get("title", "(no title)")
        summary = (n.get("summary") or "")[:100].replace("\n", " ")
        pages = n.get("pages", [])
        pg = "p%s-%s" % (pages[0], pages[-1]) if pages else ""
        nid = n.get("node_id", "?")
        print("%s[%s] %s (%s)" % (indent, nid, title, pg))
        print("%s    >> %s" % (indent, summary))
        walk(n.get("nodes", []), depth + 1)

walk(data["structure"])

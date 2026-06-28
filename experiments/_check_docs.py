import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from backend.config import CORPUS_INDEX_FILE, INDEXES_DIR

with open(CORPUS_INDEX_FILE, encoding="utf-8") as f:
    sync = json.load(f)

files = sync.get("files", {})
print(f"Docs in corpus_index.json: {len(files)}")
for doc_id, meta in files.items():
    local = Path(meta.get("local_path", ""))
    idx = INDEXES_DIR / f"{doc_id}.json"
    idx_fmt = "missing"
    if idx.exists():
        d = json.load(open(idx, encoding="utf-8"))
        idx_fmt = "pageindex" if ("structure" in d and "doc_description" in d) else "old"
    status = "OK" if local.exists() else "MISS"
    print(f"  [{status}] {meta['name']} | idx={idx_fmt} | pages={meta.get('root_sections', [])[:0]}")
    print(f"        path: {local}")

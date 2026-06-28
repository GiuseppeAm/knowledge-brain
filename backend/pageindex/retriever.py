"""
R1-R4 reasoning-based retrieval pipeline.

R1: corpus navigation   — Claude reads knowledge_tree, selects relevant docs
R2: tree search         — Claude reads node summaries, selects sections
R3: content extraction  — pages re-read from PDF (text removed by remove_text())
R4: answer generation   — streaming with citations
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Optional

import anthropic
import pdfplumber

from backend.config import (
    ANTHROPIC_API_KEY,
    INDEXES_DIR,
    MAX_DEPTH,
    MAX_SECTIONS,
    MAX_TOKENS_PER_NODE,
    RETRIEVAL_MODEL,
    SYSTEM_PROMPT,
    TEMPERATURE,
)
from backend.pageindex.corpus_index import load_knowledge_tree, serialize_for_r1
from backend.drive_sync import load_corpus_index

logger = logging.getLogger(__name__)

_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


# ── dataclasses ────────────────────────────────────────────────────────────────

@dataclass
class RetrievalSettings:
    model: str = RETRIEVAL_MODEL
    system_prompt: str = SYSTEM_PROMPT
    temperature: float = TEMPERATURE
    max_sections: int = MAX_SECTIONS
    max_depth: int = MAX_DEPTH
    max_tokens_per_node: int = MAX_TOKENS_PER_NODE


@dataclass
class RetrievalEvent:
    type: str  # "progress" | "reasoning" | "token" | "citations" | "error"
    step: Optional[str] = None
    text: Optional[str] = None
    data: Optional[list] = None

    def to_json(self) -> str:
        d: dict = {"type": self.type}
        if self.step is not None:
            d["step"] = self.step
        if self.text is not None:
            d["text"] = self.text
        if self.data is not None:
            d["data"] = self.data
        return json.dumps(d, ensure_ascii=False)


# ── helpers ────────────────────────────────────────────────────────────────────

def _estimate_tokens(text: str) -> int:
    return len(text) // 4


def _find_node(structure: list, node_id: str) -> dict | None:
    for node in structure:
        if node.get("node_id") == node_id:
            return node
        found = _find_node(node.get("nodes", []), node_id)
        if found:
            return found
    return None


def _build_id_map(nodes: list, mapping: dict) -> None:
    """Recursively build {title → doc_id} map from knowledge_tree nodes."""
    for node in nodes:
        if node["type"] == "document":
            mapping[node["title"]] = node["doc_id"]
        elif node["type"] == "folder":
            _build_id_map(node["nodes"], mapping)


def _outline_for_r2(structure: list, depth: int = 0, max_depth: int = 3) -> list[dict]:
    """Compact outline of titles + summaries for the R2 navigation prompt."""
    result = []
    for node in structure:
        entry = {
            "node_id": node.get("node_id", ""),
            "title": node.get("title", ""),
            "pages": f"{node.get('start_index', '?')}–{node.get('end_index', '?')}",
            "summary": (node.get("summary") or "")[:300],
        }
        if depth < max_depth and node.get("nodes"):
            entry["nodes"] = _outline_for_r2(node["nodes"], depth + 1, max_depth)
        result.append(entry)
    return result


def _read_pdf_pages(pdf_path: str, start_index: int, end_index: int) -> str:
    """Extract text from pages [start_index..end_index] inclusive (1-based). Returns '' on failure."""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages = pdf.pages[start_index - 1: end_index]
            return "\n".join(p.extract_text() or "" for p in pages).strip()
    except Exception as e:
        logger.warning("[R3] PDF read failed %s p.%s-%s: %s", pdf_path, start_index, end_index, e)
        return ""


def _parse_json_response(text: str) -> dict:
    """Extract the first JSON object from a model response."""
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        return json.loads(text[start:end])
    raise ValueError(f"No JSON object found in: {text[:200]}")


# ── R1: corpus navigation ──────────────────────────────────────────────────────

def _r1_corpus_navigation(
    query: str,
    kt: dict,
    settings: RetrievalSettings,
    selected_ids: list[str] | None,
) -> tuple[list[str], str]:
    """Returns (selected_doc_ids, reasoning)."""
    if selected_ids:
        return selected_ids, "Documenti selezionati esplicitamente dall'utente."

    id_map: dict[str, str] = {}
    _build_id_map(kt.get("tree", []), id_map)

    corpus_text = serialize_for_r1(kt)
    mapping_lines = "\n".join(f'  "{title}" → "{doc_id}"' for title, doc_id in id_map.items())

    prompt = (
        "Sei un navigatore del knowledge base. Il tuo compito è identificare quali documenti "
        "potrebbero contenere la risposta alla domanda dell'utente.\n\n"
        f"CORPUS:\n{corpus_text}\n\n"
        f"MAPPING TITOLO → DOC_ID (usa questi ID nella risposta):\n{mapping_lines}\n\n"
        f"DOMANDA: {query}\n\n"
        "Rispondi SOLO con un oggetto JSON nel formato:\n"
        '{"selected_docs": ["<doc_id>", "<doc_id>"], "reasoning": "spiegazione in 1-2 frasi"}\n\n'
        "IMPORTANTE: usa i DOC_ID (non i titoli) nel campo selected_docs.\n"
        "Seleziona al massimo 3 documenti. Se nessun documento è rilevante, usa selected_docs = []."
    )

    response = _client.messages.create(
        model=settings.model,
        max_tokens=512,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()
    logger.info("[R1] raw response: %s", raw)

    try:
        parsed = _parse_json_response(raw)
        raw_ids = parsed.get("selected_docs", [])
        # Resolve titles to IDs as fallback (in case model returned titles instead of IDs)
        resolved = [id_map.get(d, d) for d in raw_ids]
        return resolved, parsed.get("reasoning", "")
    except Exception as e:
        logger.error("[R1] JSON parse error: %s — raw: %s", e, raw)
        return [], f"Errore parsing R1: {e}"


# ── R2: document tree search ──────────────────────────────────────────────────

def _r2_tree_search(
    query: str,
    doc_name: str,
    doc_index: dict,
    settings: RetrievalSettings,
) -> tuple[list[str], str]:
    """Returns (selected_node_ids, reasoning)."""
    outline = _outline_for_r2(doc_index.get("structure", []), max_depth=settings.max_depth)
    prompt = (
        "Sei un navigatore dell'indice di un documento. Identifica le sezioni più rilevanti "
        "per la domanda dell'utente leggendo i titoli e i riassunti dei nodi.\n\n"
        f"DOCUMENTO: {doc_name}\n"
        f"DOMANDA: {query}\n\n"
        f"STRUTTURA (titoli + riassunti):\n{json.dumps(outline, ensure_ascii=False, indent=2)}\n\n"
        "Rispondi SOLO con un oggetto JSON nel formato:\n"
        '{"selected_nodes": ["node_id1", "node_id2"], "reasoning": "spiegazione in 1-2 frasi"}\n\n'
        f"Seleziona al massimo {settings.max_sections} nodi. Preferisci nodi foglia con "
        "le informazioni più specifiche. Se nessun nodo è rilevante, usa selected_nodes = []."
    )

    response = _client.messages.create(
        model=settings.model,
        max_tokens=512,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()
    logger.info("[R2] %s — raw: %s", doc_name, raw)

    try:
        parsed = _parse_json_response(raw)
        return parsed.get("selected_nodes", []), parsed.get("reasoning", "")
    except Exception as e:
        logger.error("[R2] JSON parse error: %s — raw: %s", e, raw)
        return [], f"Errore parsing R2: {e}"


# ── R3: content extraction ────────────────────────────────────────────────────

def _r3_extract_content(
    doc_id: str,
    doc_name: str,
    node_ids: list[str],
    doc_index: dict,
    local_path: str,
) -> list[dict]:
    """
    Re-reads pages from PDF for each selected node.
    Text was stripped from the index by remove_text() during indexing.
    """
    sections = []
    for node_id in node_ids:
        node = _find_node(doc_index.get("structure", []), node_id)
        if not node:
            logger.warning("[R3] node %s not found in %s", node_id, doc_name)
            continue

        start = node.get("start_index", 1)
        end = node.get("end_index", start)
        text = _read_pdf_pages(local_path, start, end)

        char_limit = MAX_TOKENS_PER_NODE * 4
        if len(text) > char_limit:
            text = text[:char_limit]
            logger.info(
                "[R3] %s / %s: p.%s-%s truncated to %d tokens",
                doc_name, node.get("title", ""), start, end, MAX_TOKENS_PER_NODE,
            )
        else:
            logger.info(
                "[R3] %s / %s: p.%s-%s, ~%d tokens",
                doc_name, node.get("title", ""), start, end, _estimate_tokens(text),
            )

        sections.append({
            "doc_id": doc_id,
            "doc_name": doc_name,
            "node_id": node_id,
            "title": node.get("title", ""),
            "start_page": start,
            "end_page": end,
            "text": text,
        })
    return sections


# ── R4: answer generation ─────────────────────────────────────────────────────

async def _r4_generate_answer(
    query: str,
    sections: list[dict],
    conversation_history: list[dict],
    settings: RetrievalSettings,
) -> AsyncIterator[RetrievalEvent]:
    """Async generator: yields token events then a final citations event."""
    context_parts = []
    for sec in sections:
        context_parts.append(
            f"[{sec['doc_name']} › {sec['title']} › p.{sec['start_page']}–{sec['end_page']}]\n"
            f"{sec['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    messages = list(conversation_history)
    messages.append({
        "role": "user",
        "content": f"Contesto dal knowledge base:\n\n{context}\n\nDomanda: {query}",
    })

    with _client.messages.stream(
        model=settings.model,
        max_tokens=2048,
        temperature=settings.temperature,
        system=settings.system_prompt,
        messages=messages,
    ) as stream:
        for chunk in stream.text_stream:
            yield RetrievalEvent(type="token", text=chunk)

    citations = [
        {
            "document_id": s["doc_id"],
            "document_name": s["doc_name"],
            "section_title": s["title"],
            "page_start": s["start_page"],
            "page_end": s["end_page"],
            "content": s.get("text", ""),
        }
        for s in sections
    ]
    yield RetrievalEvent(type="citations", data=citations)


# ── main entry point ──────────────────────────────────────────────────────────

async def generate_answer_stream(
    query: str,
    conversation_history: list[dict],
    selected_ids: Optional[list[str]],
    progress_callback=None,
) -> AsyncIterator[str]:
    """Full R1-R4 pipeline. Yields JSON strings for SSE."""
    import asyncio

    rs = RetrievalSettings()

    def _progress(step: str) -> str:
        return RetrievalEvent(type="progress", step=step).to_json()

    def _reasoning(step: str, text: str) -> str:
        return RetrievalEvent(type="reasoning", step=step, text=text).to_json()

    def _error(msg: str) -> str:
        return RetrievalEvent(type="error", text=msg).to_json()

    # ── R1
    yield _progress("R1: navigazione corpus…")
    await asyncio.sleep(0)

    kt = load_knowledge_tree()
    if kt is None:
        yield _error("knowledge_tree.json non trovato. Esegui POST /api/corpus/rebuild.")
        return

    doc_ids, r1_reasoning = _r1_corpus_navigation(query, kt, rs, selected_ids)
    yield _reasoning("R1", r1_reasoning)
    logger.info("[R1] selected=%s | %s", doc_ids, r1_reasoning)

    if not doc_ids:
        yield _error("Nessun documento rilevante trovato nel corpus.")
        return

    # ── R2 + R3 (per documento)
    corpus = load_corpus_index()
    all_sections: list[dict] = []

    for doc_id in doc_ids:
        doc_meta = corpus.get("files", {}).get(doc_id)
        if not doc_meta:
            logger.warning("[R2] doc %s not in corpus_index", doc_id)
            continue

        doc_name = doc_meta.get("name", doc_id)
        index_path = INDEXES_DIR / f"{doc_id}.json"
        if not index_path.exists():
            logger.warning("[R2] index missing: %s", index_path)
            continue

        try:
            with open(index_path, encoding="utf-8") as f:
                doc_index = json.load(f)
        except Exception as e:
            logger.error("[R2] cannot read index %s: %s", index_path, e)
            continue

        if not doc_index.get("structure"):
            logger.warning("[R2] %s: not in PageIndex format, skipping", doc_name)
            continue

        # R2
        yield _progress(f"R2: struttura — {doc_name}…")
        await asyncio.sleep(0)

        node_ids, r2_reasoning = _r2_tree_search(query, doc_name, doc_index, rs)
        yield _reasoning("R2", f"{doc_name}: {r2_reasoning}")
        logger.info("[R2] %s — nodes=%s | %s", doc_name, node_ids, r2_reasoning)

        if not node_ids:
            continue

        # R3
        local_path = doc_meta.get("local_path", "")
        if not Path(local_path).exists():
            logger.warning("[R3] PDF not on disk: %s", local_path)
            continue

        yield _progress(f"R3: contenuto — {doc_name}…")
        await asyncio.sleep(0)

        sections = _r3_extract_content(doc_id, doc_name, node_ids, doc_index, local_path)
        all_sections.extend(sections)

    if not all_sections:
        yield _error("Nessun contenuto estratto dai documenti selezionati.")
        return

    # ── R4
    yield _progress("R4: generazione risposta…")
    await asyncio.sleep(0)

    async for event in _r4_generate_answer(query, all_sections, conversation_history, rs):
        yield event.to_json()

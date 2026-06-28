"""
Agentic RAG retriever — CRAG-style agent loop with ChromaDB + Claude tool use.

Entry point:
    async def rag_retrieve_and_answer(
        query, conversation_history, selected_doc_ids, settings, stream=True
    ) -> AsyncIterator[RetrievalEvent]

Same RetrievalEvent types as retriever.py: "progress", "reasoning", "token", "citations", "error".
"""

import asyncio
import json
import logging
from typing import AsyncIterator, Optional

import anthropic

from backend.config import (
    ANTHROPIC_API_KEY,
    RAG_MAX_ROUNDS,
    RAG_N_RESULTS,
    RAG_CONFIDENCE_THRESHOLD,
    RAG_MIN_CONFIDENT_CHUNKS,
)
from backend.rag.indexer import search_rag
from backend.pageindex.retriever import RetrievalEvent, RetrievalSettings

logger = logging.getLogger(__name__)

_client = anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)

# ── tool definition ────────────────────────────────────────────────────────────

_SEARCH_TOOL = {
    "name": "search_corpus",
    "description": (
        "Cerca nel knowledge base usando similarità semantica. "
        "Restituisce chunk di testo con metadata e score di rilevanza (0–1)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Query di ricerca semantica",
            },
            "n_results": {
                "type": "integer",
                "description": f"Numero di chunk da restituire (default {RAG_N_RESULTS})",
                "default": RAG_N_RESULTS,
            },
        },
        "required": ["query"],
    },
}

_AGENT_SYSTEM = (
    "Sei un agente di retrieval. Cerca informazioni nel knowledge base con search_corpus.\n\n"
    "Regola principale: dopo OGNI ricerca valuta immediatamente se i risultati bastano.\n"
    "- I chunk restituiti coprono la domanda → scrivi solo: SUFFICIENT\n"
    "- La domanda è chiaramente fuori dal corpus → scrivi solo: NOT_FOUND\n"
    "- Solo se i risultati sono davvero insufficienti E una query diversa potrebbe aiutare → cerca di nuovo.\n\n"
    "Fermati al primo round utile. Non cercare per abitudine."
)


# ── main entry point ───────────────────────────────────────────────────────────

async def rag_retrieve_and_answer(
    query: str,
    conversation_history: list[dict] | None,
    selected_doc_ids: list[str] | None,
    settings: RetrievalSettings,
    stream: bool = True,
) -> AsyncIterator[RetrievalEvent]:
    """
    CRAG-style agent loop:
      Round 1–RAG_MAX_ROUNDS: search → evaluate → refine query if needed
      Final: stream answer with citations from accumulated chunks.

    Yields RetrievalEvent objects with the same types as retriever.generate_answer_stream.
    """

    # ── Agent loop ─────────────────────────────────────────────────────────────
    all_chunks: list[dict] = []
    not_found = False
    messages: list[dict] = [
        {"role": "user", "content": f"Trova informazioni per rispondere a: {query}"}
    ]

    for round_num in range(1, RAG_MAX_ROUNDS + 1):
        yield RetrievalEvent(type="progress", step=f"RAG round {round_num}…")
        await asyncio.sleep(0)

        response = await _client.messages.create(
            model=settings.model,
            max_tokens=256,
            system=_AGENT_SYSTEM,
            tools=[_SEARCH_TOOL],
            messages=messages,
        )

        # ── collect tool calls ────────────────────────────────────────────────
        tool_blocks = [
            b for b in response.content
            if b.type == "tool_use" and b.name == "search_corpus"
        ]

        if not tool_blocks:
            # Model stopped without calling tool — check verdict
            text = "".join(
                getattr(b, "text", "") for b in response.content
            ).upper()
            not_found = "NOT_FOUND" in text
            break

        # ── execute searches and yield reasoning ──────────────────────────────
        tool_results: list[dict] = []
        for block in tool_blocks:
            search_q: str = block.input.get("query", query)
            n: int = int(block.input.get("n_results", RAG_N_RESULTS))

            chunks = search_rag(search_q, n)
            if selected_doc_ids:
                chunks = [c for c in chunks if c["doc_id"] in selected_doc_ids]

            all_chunks.extend(chunks)

            yield RetrievalEvent(
                type="reasoning",
                step="RAG",
                text=f"Round {round_num}: query='{search_q}', {len(chunks)} chunk trovati",
            )
            logger.info("[RAG] round=%d query='%s' chunks=%d", round_num, search_q, len(chunks))

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(
                    [
                        {
                            "doc_name": c["doc_name"],
                            "section_title": c["section_title"],
                            "start_page": c["start_page"],
                            "end_page": c["end_page"],
                            "score": c["score"],
                            "text": c["text"][:600],
                        }
                        for c in chunks
                    ],
                    ensure_ascii=False,
                ),
            })

        # deterministic early exit: enough high-confidence chunks found
        confident = sum(1 for c in all_chunks if c.get("score", 0) >= RAG_CONFIDENCE_THRESHOLD)
        if confident >= RAG_MIN_CONFIDENT_CHUNKS:
            logger.info("[RAG] early stop at round %d: %d confident chunks (score>=%.2f)",
                        round_num, confident, RAG_CONFIDENCE_THRESHOLD)
            yield RetrievalEvent(
                type="reasoning", step="RAG",
                text=f"Round {round_num}: early stop — {confident} chunk con score≥{RAG_CONFIDENCE_THRESHOLD}",
            )
            break

        # continue agent conversation
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})

    # ── handle not-found ───────────────────────────────────────────────────────
    if not_found or not all_chunks:
        yield RetrievalEvent(
            type="error",
            text="Informazione non disponibile nei documenti indicizzati.",
        )
        return

    # ── deduplicate chunks (highest score wins per doc+chunk_index) ───────────
    seen: set[tuple[str, int]] = set()
    unique_chunks: list[dict] = []
    for c in sorted(all_chunks, key=lambda x: x.get("score", 0), reverse=True):
        key = (c["doc_id"], c["chunk_index"])
        if key not in seen:
            seen.add(key)
            unique_chunks.append(c)

    # ── answer generation (streaming) ─────────────────────────────────────────
    yield RetrievalEvent(type="progress", step="RAG: generazione risposta…")
    await asyncio.sleep(0)

    context_parts = [
        f"[{c['doc_name']} › {c['section_title']} › p.{c['start_page']}–{c['end_page']}]\n{c['text']}"
        for c in unique_chunks
    ]
    context = "\n\n---\n\n".join(context_parts)

    history = list(conversation_history or [])
    history.append({
        "role": "user",
        "content": f"Contesto dal knowledge base:\n\n{context}\n\nDomanda: {query}",
    })

    async with _client.messages.stream(
        model=settings.model,
        max_tokens=2048,
        temperature=settings.temperature,
        system=settings.system_prompt,
        messages=history,
    ) as stream_obj:
        async for chunk in stream_obj.text_stream:
            yield RetrievalEvent(type="token", text=chunk)

    yield RetrievalEvent(
        type="citations",
        data=[
            {
                "document_id": c["doc_id"],
                "document_name": c["doc_name"],
                "section_title": c["section_title"],
                "page_start": c["start_page"],
                "page_end": c["end_page"],
                "content": c["text"],
            }
            for c in unique_chunks
        ],
    )

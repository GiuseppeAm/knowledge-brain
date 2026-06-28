"""
Post-processing: generate per-node summaries for a PageIndex tree.

Called after page_index() with if_add_node_summary='no', if_add_node_text='yes'.
Uses the Anthropic SDK directly with a Semaphore (no thundering herd), exponential
backoff, and retry-on-empty (empty response == failure, never written as a summary).
"""
import asyncio
import json
import anthropic

from backend.config import (
    ANTHROPIC_API_KEY,
    TREE_MODEL,
    SUMMARY_TEMPERATURE,
    SUMMARY_CONCURRENCY,
    SUMMARY_MAX_RETRIES,
)

_SUMMARY_PROMPT = """\
You are given a section of a document. Write a concise, specific description \
of the main points covered in THIS section only.

Section text:
{text}

Return only the description, nothing else."""


def _walk(structure: list[dict]) -> list[dict]:
    """Flat list of every node in a PageIndex structure (list of root nodes)."""
    nodes: list[dict] = []
    for node in structure:
        nodes.append(node)
        nodes.extend(_walk(node.get("nodes", [])))
    return nodes


async def _summarize_one(
    node: dict,
    sem: asyncio.Semaphore,
    client: anthropic.AsyncAnthropic,
    model: str,
    temperature: float,
    max_retries: int,
) -> str | None:
    """
    Summarize a single node in-place.
    Returns None on success or if the node has no text.
    Returns node_id on permanent failure (all retries exhausted).
    """
    text = (node.get("text") or "").strip()
    if not text:
        node["summary"] = ""
        return None  # structural node with no text — acceptable

    async with sem:
        delay = 1.0
        last_err: Exception | None = None
        for _ in range(max_retries):
            try:
                resp = await client.messages.create(
                    model=model,
                    max_tokens=600,
                    temperature=temperature,
                    messages=[{"role": "user", "content": _SUMMARY_PROMPT.format(text=text)}],
                )
                summary = resp.content[0].text.strip()
                if summary:
                    node["summary"] = summary
                    return None
                # empty string from the model — counts as failure, retry
            except Exception as e:
                last_err = e
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)

    node["summary"] = ""
    if last_err:
        print(f"[summarize] node {node.get('node_id')} failed: "
              f"{type(last_err).__name__}: {last_err}")
    return node.get("node_id")  # permanent failure


async def generate_summaries(
    structure: list[dict],
    concurrency: int = SUMMARY_CONCURRENCY,
    max_retries: int = SUMMARY_MAX_RETRIES,
) -> list[str]:
    """
    Generate summaries for all nodes in a PageIndex tree in-place.

    Each node must have a 'text' field (call page_index with if_add_node_text='yes').
    After this call, remove 'text' with remove_text() if you don't want it in the index.

    Returns a list of node_ids that are still empty after all retries (should be []).
    """
    model = TREE_MODEL.removeprefix("anthropic/")
    client = anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
    nodes = _walk(structure)
    sem = asyncio.Semaphore(concurrency)
    results = await asyncio.gather(
        *[_summarize_one(n, sem, client, model, SUMMARY_TEMPERATURE, max_retries) for n in nodes]
    )
    failed = [nid for nid in results if nid is not None]
    if failed:
        print(f"[summarize] WARNING — {len(failed)} node(s) still empty after {max_retries} retries: {failed}")
    return failed


def remove_text(structure: list[dict]) -> None:
    """Strip 'text' from every node after summaries are generated."""
    for node in structure:
        node.pop("text", None)
        remove_text(node.get("nodes", []))


def _clean_for_description(structure: list[dict]) -> list[dict]:
    """Return a minimal version of the tree (title + summary only) for doc description."""
    result = []
    for node in structure:
        clean: dict = {"title": node.get("title", "")}
        if node.get("summary"):
            clean["summary"] = node["summary"]
        children = _clean_for_description(node.get("nodes", []))
        if children:
            clean["nodes"] = children
        result.append(clean)
    return result


async def generate_doc_description(
    structure: list[dict],
    client: anthropic.AsyncAnthropic | None = None,
) -> str:
    """
    Generate a one-sentence description of the full document.
    Call after generate_summaries() so summaries are available.
    """
    model = TREE_MODEL.removeprefix("anthropic/")
    if client is None:
        client = anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
    clean = _clean_for_description(structure)
    prompt = (
        "You are given the structure of a document (titles and section summaries). "
        "Generate a single sentence that describes what this document is about, "
        "specific enough to distinguish it from other documents.\n\n"
        f"Document structure:\n{json.dumps(clean, ensure_ascii=False, indent=2)}\n\n"
        "Return only the one-sentence description, nothing else."
    )
    resp = await client.messages.create(
        model=model,
        max_tokens=200,
        temperature=SUMMARY_TEMPERATURE,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text.strip()

"""
Test R1-R4 pipeline — three scenarios:
  A: Targeted query (anticipazioni fondo pensione)
  B: Discovery query (contributi minimi per prestazione)
  C: Negative query (piano marketing — not in corpus, no hallucination)

Run with:
    venv\Scripts\python.exe experiments\test_retriever.py
"""

import sys
import asyncio
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from backend.retriever import generate_answer_stream
from backend.settings_manager import load_settings


TESTS = [
    {
        "label": "A — Targeted",
        "query": "Quali sono le condizioni per richiedere un'anticipazione dal fondo pensione FPGG?",
        "selected_ids": None,
        "search_all": True,
        "expect_answer": True,   # must produce an answer
    },
    {
        "label": "B — Discovery",
        "query": "Quanti anni di iscrizione al fondo sono necessari per accedere alle prestazioni pensionistiche?",
        "selected_ids": None,
        "search_all": True,
        "expect_answer": True,
    },
    {
        "label": "C — Negative (no hallucination)",
        "query": "Qual è il piano di marketing aziendale per il lancio del nuovo prodotto assicurativo nel 2025?",
        "selected_ids": None,
        "search_all": True,
        "expect_answer": False,  # must NOT hallucinate — error/empty = PASS
    },
]

SEP = "=" * 70


async def run_test(label: str, query: str, selected_ids, search_all: bool, expect_answer: bool = True):
    settings = load_settings()
    selected = None if search_all else selected_ids
    print(f"\n{SEP}")
    print(f"TEST {label}")
    print(f"QUERY: {query}")
    print(SEP)

    answer_parts = []
    citations = []

    async for raw in generate_answer_stream(
        query=query,
        conversation_history=[],
        selected_ids=selected,
        settings=settings,
        progress_callback=None,
    ):
        try:
            evt = json.loads(raw)
        except Exception:
            print(f"[raw] {raw}")
            continue

        t = evt.get("type")
        if t == "progress":
            print(f"  [progress] {evt.get('step')}")
        elif t == "reasoning":
            step = evt.get("step", "")
            text = evt.get("text", "")
            print(f"  [reasoning/{step}] {text}")
        elif t == "token":
            answer_parts.append(evt.get("text", ""))
        elif t == "citations":
            citations = evt.get("data", [])
        elif t == "error":
            print(f"  [ERROR] {evt.get('text')}")

    answer = "".join(answer_parts)
    print(f"\nRISPOSTA:\n{answer}")
    if citations:
        print(f"\nCITAZIONI ({len(citations)}):")
        for c in citations:
            print(f"  - {c['document_name']} › {c['section_title']} p.{c['page_start']}-{c['page_end']}")
    else:
        print("\nCITAZIONI: nessuna")

    has_answer = bool(answer_parts)
    if expect_answer:
        passed = has_answer
    else:
        # Negative test: PASS if no answer was hallucinated
        passed = not has_answer
        if passed:
            print("\n[Negativo] Nessuna risposta generata — corretto, nessuna allucinazione.")

    print(f"\nRISULTATO: {'PASS' if passed else 'FAIL'}")
    return passed


async def main():
    results = []
    for t in TESTS:
        ok = await run_test(t["label"], t["query"], t["selected_ids"], t["search_all"], t.get("expect_answer", True))
        results.append((t["label"], ok))

    print(f"\n{SEP}")
    print("RIEPILOGO")
    print(SEP)
    for label, ok in results:
        print(f"  {label}: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    asyncio.run(main())

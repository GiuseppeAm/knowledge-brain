"""
Comparative eval: PageIndex vs Agentic RAG — 14 query, LLM-as-judge.

Usage:
    python experiments/eval_compare.py --phase pi      # run PageIndex queries
    python experiments/eval_compare.py --phase rag     # run RAG queries
    python experiments/eval_compare.py --phase judge   # judge + generate report
    python experiments/eval_compare.py --phase all     # all in sequence
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import pdfplumber
import anthropic

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.config import ANTHROPIC_API_KEY
from backend.drive_sync import load_corpus_index
from backend.pageindex.retriever import RetrievalSettings, generate_answer_stream
from backend.rag.retriever import rag_retrieve_and_answer

_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

RESULTS_DIR = Path(__file__).parent
PI_FILE = RESULTS_DIR / "eval_pi.json"
RAG_FILE = RESULTS_DIR / "eval_rag.json"
JUDGE_FILE = RESULTS_DIR / "eval_judgments.json"
REPORT_FILE = Path(__file__).parent.parent / "EVAL_REPORT.md"


# ── corpus setup ───────────────────────────────────────────────────────────────

# key → Drive ID dei documenti selezionati per l'eval a campione.
# Compila con i Drive ID dei tuoi documenti (li trovi in data/corpus_index.json
# dopo una sync). Le query in QUERIES sono tarate su queste categorie.
DOC_IDS = {
    "ccnl":          "DRIVE_ID_HERE",  # contratto collettivo di lavoro
    "cia":           "DRIVE_ID_HERE",  # contratto integrativo aziendale
    "polizza":       "DRIVE_ID_HERE",  # polizza vita/risparmio
    "incendio":      "DRIVE_ID_HERE",  # polizza incendio
    "fondo_san":     "DRIVE_ID_HERE",  # fondo sanitario
    "assignment":    "DRIVE_ID_HERE",  # lettera di assignment (EN/IT)
    "medical":       "DRIVE_ID_HERE",  # international medical plan
    "expat":         "DRIVE_ID_HERE",  # expat scheme
    "statuto_fp":    "DRIVE_ID_HERE",  # statuto fondo pensione
}

# Override locale (gitignored): se esiste experiments/doc_ids.local.json, i suoi
# Drive ID reali sostituiscono i placeholder qui sopra. Così lo script resta
# eseguibile in locale senza esporre gli ID nel repo pubblico.
_LOCAL_IDS = Path(__file__).parent / "doc_ids.local.json"
if _LOCAL_IDS.exists():
    DOC_IDS.update(json.loads(_LOCAL_IDS.read_text(encoding="utf-8")))


def load_doc_map():
    corpus = load_corpus_index()
    files = corpus.get("files", {})
    doc_map = {}
    for key, fid in DOC_IDS.items():
        m = files.get(fid)
        if not m:
            print(f"  WARNING: doc '{key}' ({fid}) non presente nel corpus — query relative falliranno")
            continue
        doc_map[key] = {"id": fid, "path": m.get("local_path", ""), "name": m["name"]}
    return doc_map, files


def build_queries(doc_map):
    def did(key):
        return doc_map.get(key, {}).get("id")

    return [
        # id, label, query, selected_ids, tipo, primary_doc_key
        (1,  "CCNL — preavviso dimissioni",
             "Quanti giorni di preavviso sono previsti per le dimissioni di un impiegato di 3° livello?",
             [did("ccnl")], "targeted", "ccnl"),
        (2,  "CCNL — whistleblowing",
             "Esistono tutele specifiche per i lavoratori che segnalano illeciti interni all'azienda?",
             [did("ccnl")], "discovery/negativa", "ccnl"),
        (3,  "CIA — prestazioni odontoiatriche",
             "Quali prestazioni odontoiatriche sono coperte dal CIA Generali e con quali massimali?",
             [did("cia")], "multi-sezione", "cia"),
        (4,  "CIA — acquisto auto",
             "Il contratto CIA prevede contributi o agevolazioni aziendali per l'acquisto di un'automobile?",
             [did("cia")], "discovery", "cia"),
        (5,  "Polizza — franchigia furto",
             "Qual è la franchigia applicata in caso di furto secondo la polizza Immagina Adesso?",
             [did("polizza")], "targeted", "polizza"),
        (6,  "Polizza — esclusioni incendio",
             "Quali sono le principali esclusioni dalla garanzia incendio nella polizza Immagina Adesso?",
             [did("polizza")], "multi-sezione", "polizza"),
        (7,  "Incendio 2019 — massimale",
             "Qual è il massimale previsto dalla garanzia incendio nella polizza incendio 2019?",
             [did("incendio")], "targeted", "incendio"),
        (8,  "Fondo sanitario — odontoiatria",
             "Come funziona il rimborso delle prestazioni odontoiatriche nel fondo sanitario?",
             [did("fondo_san")], "targeted", "fondo_san"),
        (9,  "Assignment — durata e sede",
             "Qual è la durata e la sede dell'assignment descritto nella lettera di incarico?",
             [did("assignment")], "targeted", "assignment"),
        (10, "Assignment — trattamento economico",
             "Quali indennità o componenti di trattamento economico sono previste per l'assignment?",
             [did("assignment")], "targeted", "assignment"),
        (11, "Medical Plan — copertura",
             "Quale copertura sanitaria prevede l'International Medical Plan Addendum?",
             [did("medical")], "targeted", "medical"),
        (12, "Expat Scheme — coperture",
             "Quali sono le principali coperture offerte dal Generali Expat Scheme?",
             [did("expat")], "multi-sezione", "expat"),
        (13, "Statuto FP — anni iscrizione",
             "Quanti anni di iscrizione sono richiesti per accedere alla prestazione pensionistica?",
             [did("statuto_fp")], "targeted", "statuto_fp"),
        (14, "Statuto FP — anticipazioni",
             "A quali condizioni è possibile richiedere un'anticipazione della posizione individuale?",
             [did("statuto_fp")], "discovery", "statuto_fp"),
        (15, "Cross — benefici sanitari",
             "Quali benefici sanitari aggiuntivi ottengo tra CIA Generali e CCNL funzionari?",
             None, "cross-documento", "cia"),
        (16, "Cross — rimborso occhiali",
             "Ho diritto al rimborso delle spese per l'acquisto di occhiali da vista?",
             None, "cross-documento", "fondo_san"),
    ]


# ── runners ────────────────────────────────────────────────────────────────────

async def run_pageindex(query: str, selected_ids) -> dict:
    t0 = time.time()
    tokens, citations, reasoning, error = [], [], [], None
    try:
        async for raw in generate_answer_stream(
            query=query,
            conversation_history=[],
            selected_ids=selected_ids,
        ):
            try:
                ev = json.loads(raw)
            except Exception:
                continue
            t = ev.get("type", "")
            if t == "token":
                tokens.append(ev.get("text", ""))
            elif t == "citations":
                citations = ev.get("data", [])
            elif t == "reasoning":
                reasoning.append(f"[{ev.get('step','')}] {ev.get('text','')[:120]}")
            elif t == "error":
                error = ev.get("text", "")
    except Exception as e:
        error = str(e)
    return {
        "answer": "".join(tokens),
        "citations": citations,
        "reasoning": reasoning,
        "elapsed": round(time.time() - t0, 1),
        "error": error,
    }


async def run_rag(query: str, selected_ids) -> dict:
    t0 = time.time()
    tokens, citations, reasoning, error = [], [], [], None
    rounds = 0
    rs = RetrievalSettings()
    try:
        async for ev in rag_retrieve_and_answer(
            query=query,
            conversation_history=None,
            selected_doc_ids=selected_ids,
            settings=rs,
        ):
            if ev.type == "token":
                tokens.append(ev.text)
            elif ev.type == "citations":
                citations = ev.data or []
            elif ev.type == "reasoning":
                reasoning.append((ev.text or "")[:120])
                try:
                    r = int((ev.text or "").split("Round")[1].split(":")[0].strip())
                    rounds = max(rounds, r)
                except Exception:
                    pass
            elif ev.type == "error":
                error = ev.text
    except Exception as e:
        error = str(e)
    answer = "".join(tokens)
    # Il "not found" del CRAG arriva come evento error ma è una risposta valida
    # (declino): il giudice deve valutarla come tale, non come crash.
    if not answer.strip() and error and "non disponibile" in error.lower():
        answer, error = error, None
    return {
        "answer": answer,
        "citations": citations,
        "reasoning": reasoning,
        "elapsed": round(time.time() - t0, 1),
        "rounds": rounds,
        "error": error,
    }


# ── judge ──────────────────────────────────────────────────────────────────────

def read_cited_pages(citations: list, corpus_files: dict, max_pages: int = 8) -> str:
    parts = []
    seen = set()
    for c in citations[:6]:
        doc_id = c.get("document_id", "")
        local_path = corpus_files.get(doc_id, {}).get("local_path", "")
        if not local_path or not Path(local_path).exists():
            continue
        start_p = c.get("page_start", 1)
        end_p = min(c.get("page_end", start_p), start_p + 1)
        for p in range(start_p, end_p + 1):
            key = (local_path, p)
            if key in seen or len(seen) >= max_pages:
                continue
            seen.add(key)
            try:
                with pdfplumber.open(local_path) as pdf:
                    if p <= len(pdf.pages):
                        text = (pdf.pages[p - 1].extract_text() or "")[:800]
                        doc_name = c.get("document_name", Path(local_path).name)
                        parts.append(f"[{doc_name}, p.{p}]\n{text}")
            except Exception:
                pass
    return "\n\n---\n\n".join(parts) if parts else "[nessuna pagina disponibile]"


def judge_answer(query: str, answer: str, citations: list, corpus_files: dict) -> dict:
    cited = read_cited_pages(citations, corpus_files)
    is_not_found = (not answer.strip()) or "[NOT FOUND" in answer or "non disponibile" in answer.lower()[:100]

    ans_short = answer[:2000].replace("\n", " ")
    cited_short = cited[:4000]
    json_schema = '{"correttezza": <0-3>, "citazione_ok": <true/false>, "allucinazione": <true/false>, "note": "<max 10 parole>"}'
    json_note = "IMPORTANTE: rispondi con il solo oggetto JSON, nessun testo prima o dopo."

    if is_not_found:
        prompt = (
            f"Domanda: {query}\n"
            f"Risposta sistema: {ans_short}\n"
            f"Testo documenti: {cited_short}\n\n"
            f"Il sistema ha detto 'non trovato'. Era corretto?\n"
            f"correttezza 3=corretto non trovare, 0=informazione disponibile ma non trovata.\n"
            f"{json_note}\n{json_schema}"
        )
    else:
        prompt = (
            f"Domanda: {query}\n"
            f"Risposta sistema: {ans_short}\n"
            f"Pagine citate: {cited_short}\n\n"
            f"Valuta: correttezza 0-3, citazione_ok, allucinazione.\n"
            f"0=sbagliato, 1=parziale, 2=corretto incompleto, 3=corretto completo.\n"
            f"{json_note}\n{json_schema}"
        )

    for attempt in range(3):
        try:
            resp = _client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=300,
                temperature=0,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.content[0].text.strip()
            start = text.find("{")
            end = text.rfind("}") + 1
            if start < 0 or end <= 0:
                raise ValueError(f"No JSON found: {text[:200]}")
            return json.loads(text[start:end])
        except Exception as e:
            if attempt == 2:
                return {"correttezza": -1, "citazione_ok": False, "allucinazione": False,
                        "note": f"judge error: {e}"}
            import time as _t; _t.sleep(2)


# ── phases ─────────────────────────────────────────────────────────────────────

async def phase_pi(queries):
    results = {}
    existing = json.loads(PI_FILE.read_text(encoding="utf-8")) if PI_FILE.exists() else {}
    for qid, label, query, selected_ids, qtype, primary in queries:
        key = str(qid)
        if key in existing:
            print(f"  [{qid:2d}] SKIP (già in cache): {label}")
            results[key] = existing[key]
            continue
        print(f"  [{qid:2d}] PageIndex: {label}...", end=" ", flush=True)
        t0 = time.time()
        res = await run_pageindex(query, selected_ids)
        res.update({"id": qid, "label": label, "query": query, "type": qtype, "primary_doc": primary})
        results[key] = res
        PI_FILE.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        status = "ERROR" if res["error"] else f"{len(res['answer'])} chars"
        print(f"{res['elapsed']}s — {status}")
    return results


async def phase_rag(queries):
    results = {}
    existing = json.loads(RAG_FILE.read_text(encoding="utf-8")) if RAG_FILE.exists() else {}
    for qid, label, query, selected_ids, qtype, primary in queries:
        key = str(qid)
        if key in existing:
            print(f"  [{qid:2d}] SKIP (già in cache): {label}")
            results[key] = existing[key]
            continue
        print(f"  [{qid:2d}] RAG: {label}...", end=" ", flush=True)
        res = await run_rag(query, selected_ids)
        res.update({"id": qid, "label": label, "query": query, "type": qtype, "primary_doc": primary})
        results[key] = res
        RAG_FILE.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        status = "ERROR" if res["error"] else f"{len(res['answer'])} chars, {res.get('rounds',0)} rounds"
        print(f"{res['elapsed']}s — {status}")
    return results


def phase_judge(pi_results, rag_results, corpus_files):
    judgments = {}
    existing = json.loads(JUDGE_FILE.read_text(encoding="utf-8")) if JUDGE_FILE.exists() else {}

    for key in pi_results:
        pi = pi_results[key]
        rag = rag_results.get(key, {})
        label = pi.get("label", key)
        query = pi.get("query", "")

        pi_key = f"pi_{key}"
        rag_key = f"rag_{key}"

        if pi_key in existing and rag_key in existing:
            print(f"  [{key:>2}] SKIP (già in cache): {label}")
            judgments[pi_key] = existing[pi_key]
            judgments[rag_key] = existing[rag_key]
            continue

        print(f"  [{key:>2}] Judging: {label}...", end=" ", flush=True)
        if pi_key not in existing:
            judgments[pi_key] = judge_answer(query, pi.get("answer", ""), pi.get("citations", []), corpus_files)
        else:
            judgments[pi_key] = existing[pi_key]

        if rag_key not in existing:
            judgments[rag_key] = judge_answer(query, rag.get("answer", ""), rag.get("citations", []), corpus_files)
        else:
            judgments[rag_key] = existing[rag_key]

        JUDGE_FILE.write_text(json.dumps(judgments, indent=2, ensure_ascii=False), encoding="utf-8")
        pi_s = judgments[pi_key]["correttezza"]
        rag_s = judgments[rag_key]["correttezza"]
        print(f"PI={pi_s} RAG={rag_s}")

    return judgments


# ── report generation ──────────────────────────────────────────────────────────

def generate_report(pi_results, rag_results, judgments, doc_map):
    lines = []

    def _h(text): lines.append(f"\n{text}")
    def _row(*cols): lines.append("| " + " | ".join(str(c) for c in cols) + " |")
    def _sep(*cols): lines.append("|" + "|".join("-" * (len(str(c)) + 2) for c in cols) + "|")

    pi_scores = [judgments.get(f"pi_{k}", {}).get("correttezza", -1) for k in pi_results]
    rag_scores = [judgments.get(f"rag_{k}", {}).get("correttezza", -1) for k in pi_results]
    valid_pi = [s for s in pi_scores if s >= 0]
    valid_rag = [s for s in rag_scores if s >= 0]
    avg_pi = sum(valid_pi) / len(valid_pi) if valid_pi else 0
    avg_rag = sum(valid_rag) / len(valid_rag) if valid_rag else 0

    pi_wins = sum(1 for p, r in zip(pi_scores, rag_scores) if p >= 0 and r >= 0 and p > r)
    rag_wins = sum(1 for p, r in zip(pi_scores, rag_scores) if p >= 0 and r >= 0 and r > p)
    ties = sum(1 for p, r in zip(pi_scores, rag_scores) if p >= 0 and r >= 0 and p == r)

    pi_halluc = sum(1 for k in pi_results if judgments.get(f"pi_{k}", {}).get("allucinazione", False))
    rag_halluc = sum(1 for k in rag_results if judgments.get(f"rag_{k}", {}).get("allucinazione", False))
    pi_cit_ok = sum(1 for k in pi_results if judgments.get(f"pi_{k}", {}).get("citazione_ok", False))
    rag_cit_ok = sum(1 for k in rag_results if judgments.get(f"rag_{k}", {}).get("citazione_ok", False))
    n = len(pi_results)

    pi_times = [pi_results[k].get("elapsed", 0) for k in pi_results]
    rag_times = [rag_results[k].get("elapsed", 0) for k in rag_results if k in rag_results]

    _h("# EVAL REPORT — PageIndex vs Agentic RAG")
    lines.append(f"\n**Data:** {time.strftime('%Y-%m-%d')}  ")
    lines.append(f"**Corpus:** {len(doc_map)} documenti · "
                 + " · ".join(v["name"] for v in doc_map.values()))
    lines.append(f"**Query:** {n} totali (targeted, multi-sezione, discovery, negativa, cross-documento)  ")
    lines.append(f"**Giudice:** claude-haiku-4-5 (LLM-as-judge, scala 0–3)  ")

    _h("---\n## Sommario esecutivo")
    winner = "PageIndex" if avg_pi > avg_rag else ("RAG" if avg_rag > avg_pi else "Pareggio")
    lines.append(f"\n**Vincitore overall:** {winner}  ")
    lines.append(f"Score medio — PageIndex: **{avg_pi:.2f}/3** · RAG: **{avg_rag:.2f}/3**  ")
    lines.append(f"Win/Tie/Loss — PageIndex: **{pi_wins}W / {ties}T / {rag_wins}L**  ")
    lines.append(f"Hallucination rate — PageIndex: {pi_halluc}/{n} · RAG: {rag_halluc}/{n}  ")
    lines.append(f"Citation precision — PageIndex: {pi_cit_ok}/{n} · RAG: {rag_cit_ok}/{n}  ")
    avg_pi_t = sum(pi_times) / len(pi_times) if pi_times else 0
    avg_rag_t = sum(rag_times) / len(rag_times) if rag_times else 0
    lines.append(f"Latenza media — PageIndex: {avg_pi_t:.0f}s · RAG: {avg_rag_t:.0f}s  ")

    _h("---\n## Risultati per query")
    lines.append("")
    _row("ID", "Label", "Tipo", "PI score", "RAG score", "Vincitore", "PI halluc", "RAG halluc", "Nota giudice PI", "Nota giudice RAG")
    _row("---", "---", "---", "---", "---", "---", "---", "---", "---", "---")
    for k in sorted(pi_results.keys(), key=int):
        pi = pi_results[k]
        rag = rag_results.get(k, {})
        pj = judgments.get(f"pi_{k}", {})
        rj = judgments.get(f"rag_{k}", {})
        ps = pj.get("correttezza", -1)
        rs_ = rj.get("correttezza", -1)
        if ps > rs_:
            w = "**PI**"
        elif rs_ > ps:
            w = "**RAG**"
        else:
            w = "Pareggio"
        ph = "✗" if pj.get("allucinazione") else "✓"
        rh = "✗" if rj.get("allucinazione") else "✓"
        _row(k, pi.get("label",""), pi.get("type",""), f"{ps}/3", f"{rs_}/3", w, ph, rh,
             pj.get("note","")[:60], rj.get("note","")[:60])

    _h("---\n## Score per categoria")
    lines.append("")
    categories = {}
    for k in pi_results:
        t = pi_results[k].get("type", "altro")
        pj = judgments.get(f"pi_{k}", {})
        rj = judgments.get(f"rag_{k}", {})
        categories.setdefault(t, {"pi": [], "rag": []})
        if pj.get("correttezza", -1) >= 0:
            categories[t]["pi"].append(pj["correttezza"])
        if rj.get("correttezza", -1) >= 0:
            categories[t]["rag"].append(rj["correttezza"])

    _row("Categoria", "N query", "PI avg", "RAG avg", "Migliore")
    _row("---", "---", "---", "---", "---")
    for cat, scores in sorted(categories.items()):
        ap = sum(scores["pi"]) / len(scores["pi"]) if scores["pi"] else 0
        ar = sum(scores["rag"]) / len(scores["rag"]) if scores["rag"] else 0
        best = "PI" if ap > ar else ("RAG" if ar > ap else "Pareggio")
        _row(cat, len(scores["pi"]), f"{ap:.2f}", f"{ar:.2f}", best)

    _h("---\n## Latenze")
    lines.append("")
    _row("Sistema", "Media (s)", "Min (s)", "Max (s)")
    _row("---", "---", "---", "---")
    if pi_times:
        _row("PageIndex", f"{sum(pi_times)/len(pi_times):.0f}", f"{min(pi_times):.0f}", f"{max(pi_times):.0f}")
    if rag_times:
        _row("RAG", f"{sum(rag_times)/len(rag_times):.0f}", f"{min(rag_times):.0f}", f"{max(rag_times):.0f}")

    rag_rounds = [rag_results[k].get("rounds", 0) for k in rag_results]
    if rag_rounds:
        avg_rounds = sum(rag_rounds) / len(rag_rounds)
        lines.append(f"\nRAG rounds medi: **{avg_rounds:.1f}** (max {max(rag_rounds)})")

    _h("---\n## Dettaglio risposte")
    for k in sorted(pi_results.keys(), key=int):
        pi = pi_results[k]
        rag = rag_results.get(k, {})
        pj = judgments.get(f"pi_{k}", {})
        rj = judgments.get(f"rag_{k}", {})
        _h(f"### Q{k} — {pi.get('label','')}")
        lines.append(f"\n**Query:** {pi.get('query','')}")
        lines.append(f"\n**Tipo:** {pi.get('type','')} | **Documento:** {pi.get('primary_doc','')}")
        lines.append(f"\n**PageIndex** (score {pj.get('correttezza',-1)}/3 · {pi.get('elapsed',0)}s · cit_ok={pj.get('citazione_ok')} · halluc={pj.get('allucinazione')})")
        ans = pi.get("answer", pi.get("error", "n/a"))
        lines.append(f"\n> {ans[:400].replace(chr(10), ' ')}{'...' if len(ans) > 400 else ''}")
        lines.append(f"\n*Giudice:* {pj.get('note','')}")

        lines.append(f"\n**RAG** (score {rj.get('correttezza',-1)}/3 · {rag.get('elapsed',0)}s · rounds={rag.get('rounds',0)} · cit_ok={rj.get('citazione_ok')} · halluc={rj.get('allucinazione')})")
        ans_r = rag.get("answer", rag.get("error", "n/a"))
        lines.append(f"\n> {ans_r[:400].replace(chr(10), ' ')}{'...' if len(ans_r) > 400 else ''}")
        lines.append(f"\n*Giudice:* {rj.get('note','')}")
        lines.append("")

    _h("---\n## Analisi qualitativa")
    lines.append("""
**Quando PageIndex vince:**
- Query su sezioni strutturate con numerazione articoli (Art. X): la navigazione R1→R2 individua il nodo esatto
- Documenti lunghi con indice gerarchico: il tree search porta direttamente alla sezione rilevante
- Query che richiedono il testo integrale di una clausola: R3 rilegge la pagina esatta

**Quando RAG vince:**
- Query discovery su argomenti non esplicitamente titolati: la similitudine semantica trova il contenuto anche senza header strutturato
- Query cross-documento: il vector search scannerizza tutto il corpus in un round
- Query con terminologia diversa dal titolo delle sezioni

**Limitazione comune:**
- Entrambi dipendono dalla qualità del testo estratto da pdfplumber (artefatti OCR e paginazione)
""")

    _h("---")
    lines.append("*Generato automaticamente da experiments/eval_compare.py*")

    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport scritto: {REPORT_FILE}")


# ── main ───────────────────────────────────────────────────────────────────────

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["pi", "rag", "judge", "all"], default="all")
    args = parser.parse_args()

    doc_map, corpus_files = load_doc_map()
    queries = build_queries(doc_map)

    print(f"Corpus: {list(doc_map.keys())}")
    print(f"Query: {len(queries)}")

    if args.phase in ("pi", "all"):
        print("\n--- FASE 1: PageIndex ---")
        pi_results = await phase_pi(queries)
    else:
        pi_results = json.loads(PI_FILE.read_text(encoding="utf-8")) if PI_FILE.exists() else {}

    if args.phase in ("rag", "all"):
        print("\n--- FASE 2: RAG ---")
        rag_results = await phase_rag(queries)
    else:
        rag_results = json.loads(RAG_FILE.read_text(encoding="utf-8")) if RAG_FILE.exists() else {}

    if args.phase in ("judge", "all"):
        print("\n--- FASE 3: Judge ---")
        judgments = phase_judge(pi_results, rag_results, corpus_files)
        print("\n--- FASE 4: Report ---")
        generate_report(pi_results, rag_results, judgments, doc_map)

    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())

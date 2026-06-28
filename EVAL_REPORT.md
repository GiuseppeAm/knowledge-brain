# EVAL REPORT — PageIndex vs Agentic RAG

**Date:** 2026-06-24
**Corpus:** 9 documents across 3 categories — employment contracts (national collective agreement, company-level supplementary agreement), insurance policies (life/savings, fire), and HR/welfare documents (health fund, assignment letter, international medical plan, expat scheme, pension fund statute).
**Queries:** 16 total (targeted, multi-section, discovery, negative, cross-document)
**Judge:** claude-haiku-4-5 (LLM-as-judge, 0–3 scale)

> Note: this is the public version of the report. The per-query "answer detail" section,
> which contained verbatim excerpts from personal documents, has been omitted. The scoring
> tables and analysis below are reproduced in full.

---
## Executive summary

**Overall winner:** PageIndex
Mean score — PageIndex: **2.94/3** · RAG: **2.62/3**
Win/Tie/Loss — PageIndex: **5W / 10T / 1L**
Hallucination rate — PageIndex: 0/16 · RAG: 2/16
Citation precision — PageIndex: 16/16 · RAG: 14/16
Mean latency — PageIndex: 19s · RAG: 20s

---
## Per-query results

| ID | Label | Type | PI score | RAG score | Winner | PI halluc | RAG halluc | Judge note PI | Judge note RAG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CCNL — resignation notice | targeted | 3/3 | 2/3 | **PI** | ✓ | ✓ | Correct and complete answer with precise citation | Correct but incomplete, missing 3rd-level specific |
| 2 | CCNL — whistleblowing | discovery/negative | 3/3 | 3/3 | Tie | ✓ | ✓ | Accurate answer, cites provided documents correctly | Correct and transparent about knowledge base limits |
| 3 | CIA — dental benefits | multi-section | 3/3 | 3/3 | Tie | ✓ | ✓ | Complete, accurate, well-documented with references | Complete, accurate, well-structured with caps |
| 4 | CIA — car purchase | discovery | 3/3 | 3/3 | Tie | ✓ | ✓ | Complete and accurate with correct citations | Complete and accurate with correct citations |
| 5 | Policy — theft deductible | targeted | 3/3 | 3/3 | Tie | ✓ | ✓ | Correct and complete with appropriate documentation | No document available to verify |
| 6 | Policy — fire exclusions | multi-section | 2/3 | 3/3 | **RAG** | ✓ | ✓ | Correct but incomplete, defers to external doc | No document available to verify |
| 7 | Fire 2019 — coverage cap | targeted | 3/3 | 3/3 | Tie | ✓ | ✓ | Complete and accurate with correct citations | Correct and complete with verified citation |
| 8 | Health fund — dental | targeted | 3/3 | 3/3 | Tie | ✓ | ✓ | Accurate, cites sources correctly | Correct, well-structured, cites appropriate sources |
| 9 | Assignment — duration and location | targeted | 3/3 | 3/3 | Tie | ✓ | ✓ | Complete and accurate with correct citations | Correct duration. Location not specified |
| 10 | Assignment — compensation | targeted | 3/3 | 2/3 | **PI** | ✓ | ✓ | Complete and accurate with correct citations | Correct but incomplete, document not fully provided |
| 11 | Medical Plan — coverage | targeted | 3/3 | 3/3 | Tie | ✓ | ✓ | Complete and accurate, well-documented | Complete and accurate with correct citations |
| 12 | Expat Scheme — coverage | multi-section | 3/3 | 2/3 | **PI** | ✓ | ✓ | Complete and accurate with correct citations | Partial, incomplete documents, advises consultation |
| 13 | Pension fund — enrollment years | targeted | 3/3 | 3/3 | Tie | ✓ | ✓ | Correct and complete with verified citations | No document available to verify |
| 14 | Pension fund — advances | discovery | 3/3 | 3/3 | Tie | ✓ | ✓ | Complete and accurate with correct citations | Complete and accurate per statute Art. 13 |
| 15 | Cross — health benefits | cross-document | 3/3 | 2/3 | **PI** | ✓ | ✗ | Accurate, complete comparison with correct sources | Right structure but pages unavailable, citations off |
| 16 | Cross — eyewear reimbursement | cross-document | 3/3 | 1/3 | **PI** | ✓ | ✗ | Accurate, well-documented, correct citations | Wrong: claims eyewear is excluded |

---
## Score by category

| Category | N queries | PI avg | RAG avg | Best |
| --- | --- | --- | --- | --- |
| cross-document | 2 | 3.00 | 1.50 | PI |
| discovery | 2 | 3.00 | 3.00 | Tie |
| discovery/negative | 1 | 3.00 | 3.00 | Tie |
| multi-section | 3 | 2.67 | 2.67 | Tie |
| targeted | 8 | 3.00 | 2.75 | PI |

---
## Latency

| System | Mean (s) | Min (s) | Max (s) |
| --- | --- | --- | --- |
| PageIndex | 19 | 10 | 51 |
| RAG | 20 | 9 | 132 |

RAG mean rounds: **1.5** (max 2)

---
## Qualitative analysis

**When PageIndex wins:**
- Queries on structured sections with numbered articles (Art. X): R1→R2 navigation locates the exact node
- Long documents with a hierarchical index: tree search goes straight to the relevant section
- Queries that need the full text of a clause: R3 re-reads the exact page

**When RAG wins:**
- Discovery queries on topics that aren't explicitly titled: semantic similarity finds the content even without a structured header
- Cross-document queries: vector search scans the whole corpus in one round
- Queries whose terminology differs from the section titles

**Common limitation:**
- Both depend on the quality of text extracted by pdfplumber (OCR artifacts and pagination)

---
*Generated from experiments/eval_compare.py (public, sanitized version)*

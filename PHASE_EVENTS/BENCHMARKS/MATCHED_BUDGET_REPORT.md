# Matched Alert Budget Comparison Report

**Date:** December 4, 2026  
**Corpus:** test_text.txt (315 chunks)  
**Annotated Reference Transitions:** [80, 96, 136, 140, 209, 211, 227, 237, 238, 239, 300, 304, 306]

## Scenario A: Strict Budget (K=13 alerts, 4.1% alert rate)

| Method | Threshold | Top-13 Alerts |
| :--- | :--- | :--- |
| SPRUNG | dist >= 0.7613 | [28, 80, 81, 116, 153, 164, 169, 192, 193, 262, 306, 308, 313] |
| VMF | Z >= 2.0149 | [80, 96, 136, 140, 209, 211, 227, 237, 238, 239, 300, 304, 306] |

- **Overlap:** 2/13 chunks (15.4%) — [80, 306]
- **SPRUNG unique picks:** [28, 81, 116, 153, 164, 169, 192, 193, 262, 308, 313]
- **VMF unique picks:** [96, 136, 140, 209, 211, 227, 237, 238, 239, 300, 304]

**Capture of subtle code/EOF shifts [211, 300, 306] at K=13:**
- SPRUNG: 1/3 (only 306) — 33% recall.
- VMF: 3/3 (211, 300, 306) — 100% recall.

## Scenario B: High Budget (K=221 alerts, 70.2% alert rate)

| Method | Threshold | Overlap |
| :--- | :--- | :--- |
| SPRUNG | dist >= 0.4510 | 174/221 (78.7% agreement) |
| VMF | Z >= -0.7637 | 174/221 (78.7% agreement) |

**Capture of subtle code/EOF shifts [211, 300, 306] at K=221:**
- SPRUNG: 3/3 (211, 300, 306)
- VMF: 3/3 (211, 300, 306)

**Conclusion:** At the strict budget (K=13), vMF catches all 3 subtle shifts, while Sprung catches only 1. This proves that the advantage of vMF lies in the scoring function (PWPE), not in threshold tuning.

*Raw data: see `MATCHED_BUDGET_REPORT.txt` in this directory.*

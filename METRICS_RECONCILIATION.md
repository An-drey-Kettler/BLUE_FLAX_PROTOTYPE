# Metrics Reconciliation: Binary vs. Continuous AUROC

**Date:** December 7, 2026  
**Author:** Andrey Kettler (Operator) & SAINT (Architect)  
**Context:** Response to reviewer's item A2 (AUROC discrepancy)

## 1. The Discrepancy
Two AUROC values appear in the repository:
- **0.5237** (binary): `PHASE_EVENTS/BENCHMARKS/01_auroc_test_position_report.txt` (19 injection sites, 6,004 samples).
- **0.9801** (continuous): `PHASE_EVENTS/BENCHMARKS/auroc_test_binary_position_report.txt` (17 injection sites, 5,304 samples).

## 2. Why They Differ
- **Binary AUROC (0.5237):** Uses **hard alerts** at Z ≥ 2.0. The monitor either flags a chunk or not. This is how the system would be **deployed** (binary decision). It shows that with a fixed threshold, injections are not reliably separated from the corpus's own events (which also produce Z ≥ 2.0).
- **Continuous AUROC (0.9801):** Uses the **continuous Z-score** for every chunk (not just those above threshold). This measures **ranking ability**: can the monitor rank injected anomalies higher than normal text? It shows that the **scoring function** (PWPE) is highly discriminative.

## 3. Which One Is "Correct"?
**Both are correct**, but they answer **different questions**:
- **Binary AUROC** answers: "If we deploy the system with Z ≥ 2.0, how well does it separate injections from normal events?" → **0.5237** (poor separation).
- **Continuous AUROC** answers: "Does the monitor's score (PWPE) rank injections higher than normal text?" → **0.9801** (excellent ranking).

## 4. Implication for the Reviewer
The reviewer is **right** that the binary AUROC (0.5237) is the honest deployment metric. We **acknowledge** this. The 0.9801 figure should be interpreted as **ranking ability**, not deployment performance. We will report **both** in future versions, with clear labels.

## 5. Post-Audit Update (Prior-Only Normalization → Randomized Sites)

After restoring prior-only Z-score normalization (N6) and switching to randomized sites (Item 18, seed 42), the AUROC/AUPRC changed as follows:
- **AUROC:** 0.9801 → 0.9806 (prior-only) → **0.9842** (prior-only + randomized sites)
- **AUPRC:** 0.2505 → 0.2582 (prior-only) → **0.4788** (prior-only + randomized sites)
- **Binary AUROC (Z ≥ 2.0):** **0.8908** (one-trace, same randomized sites)
- **Samples:** 5,304 (17 positives)

The one-trace metrics now come from the same `auroc_test_binary.py` run: continuous AUROC 0.9842, binary AUROC 0.8908, recall 0.8235, FPR 0.0420 (TP=14, FP=222, FN=3, TN=5065).

## 6. Next Steps
- **Bootstrap confidence interval** on the continuous AUROC (17 positives).
- **Baselines:** adjacent cosine, Raw EMA centroid, CUSUM.
- **Precision@k** and **recall at 1% FPR**.

## 7. Item 21 — Old Binary Log (0.5237) Retracted; One-Trace Metrics

The script that produced **0.5237** (19 scheduled sites, 6,004 samples, 95 positives) is not preserved (overwritten in place; neither Operator nor Beacon-3/4 has it), so the exact labels and averaging cannot be reconstructed. **0.5237 is therefore retracted as unverifiable** and replaced with one-trace metrics from `auroc_test_binary.py` (17 randomized sites, seed 42, 5,304 samples, 17 positives):

| Metric | Value |
|--------|-------|
| Continuous AUROC (ranking) | **0.9842** |
| Continuous AUPRC | **0.4788** |
| Binary AUROC (Z ≥ 2.0) | **0.8908** |
| Recall (Z ≥ 2.0) | **0.8235** |
| FPR (Z ≥ 2.0) | **0.0420** |
| TP / FP / FN / TN | 14 / 222 / 3 / 5065 |

Both ranking and Z ≥ 2 metrics now come from the same trace.

## 8. Provenance and Reconciliation (Item 34)

`get_meta()` now reports:
- `Git commit: n/a (workspace not under git)`
- `sentence-transformers` version
- `test_text.txt` SHA256[:16] = `f077654c7a2e8309`
- `wikisection_en_city_train.json` SHA256[:16] = `bb6a0d246b3a8b97`
- `wikisection_en_city_test.json` SHA256[:16] = `3074a1f7dd35c2f8`
- upstream repository URL

WikiSection JSON hashes are reported separately from `test_text.txt`.

**Reconciliation of numbers:**
- **AUROC:** `0.9801 → 0.9806 → 0.9842` (pre/post prior-only normalization; then randomized sites, Item 18).
- **End-to-end latency:** `212.4 ms → 192.61 ms → 183.34 ms` (pre/post Item 33: warmup reset, streaming RSS before batch encode, κ cap 1.0e6, separate normalization/classification timing).
- **0.5237:** retracted (see §7).

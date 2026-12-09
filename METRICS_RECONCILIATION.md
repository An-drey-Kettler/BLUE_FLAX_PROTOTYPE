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

## 5. Post-Audit Update (Prior-Only Normalization)

After restoring prior-only Z-score normalization (review item N6), the AUROC/AUPRC changed slightly:
- **AUROC:** 0.9806 (was 0.9801)
- **AUPRC:** 0.2582 (was 0.2505)
- **Samples:** 5,304 (17 positives)

This confirms that the correction (prior-only) does not undermine the ranking ability, and the updated figures are the ones to cite.

## 6. Next Steps
- **Bootstrap confidence interval** on the continuous AUROC (17 positives).
- **Baselines:** adjacent cosine, Raw EMA centroid, CUSUM.
- **Precision@k** and **recall at 1% FPR**.

# PROJECT_BLUE_FLAX: Technical Report v4 (Audited)

**Date:** December 7, 2026  
**Author:** Andrey Kettler  
**Status:** Audited Technical Report (Commit-Verified)  
**AI Assistance Disclosure:** In accordance with COPE/ICMJE transparency guidelines:
- **Code generation & mathematical verification:** DeepSeek (V3/R1) was used for coding and formal verification.
- **Editorial auditing & structuring:** Google Search AI Mode / Gemini was used for editorial review and structural organization.
- **Annotation:** LLM-assisted annotation (DeepSeek) was used for initial labeling, but all final annotations were manually verified by the author (Andrey Kettler).

## 1. Abstract
Audited technical overview of the **BLUE_FLAX** prototype incorporating Daniel Friedman's (Active Inference Institute) review points, formalizing a precision-weighted predictive-coding change detector on the 384-dimensional unit hypersphere ($S^{383}$) using the von Mises-Fisher (vMF) distribution, benchmarked across synthetic, WikiSection, TextTiling, and Intel Core i3 edge hardware.

## 2. Mathematical Framework
Tracks incoming semantic chunks as unit vectors $x_t \in S^{383}$ against an EMA resultant vector $\mu_t$ ($\beta = 0.85$). Directional concentration $\kappa_t$ is estimated via Banerjee's approximation, yielding a Precision-Weighted Prediction Error ($\text{PWPE}_t$) causally computed from prior state without look-ahead leakage.
For fixed concentration κ, PWPEₜ equals the relative log-likelihood ratio between the mean direction and the observation: PWPEₜ = ln[p(μ̂ₜ₋₁)/p(xₜ)] = κₜ₋₁ (1 − μ̂ₜ₋₁ᵀ xₜ). The normalizer ln C_d(κₜ₋₁) cancels within this ratio but varies across κ; a variational free-energy interpretation would require a specified posterior and objective and is therefore not claimed here.

## 3. Empirical Benchmarks & Metric Reconciliation
- **Ablation & Splicing:** vMF weighting detects `14` events vs. `11` for raw EMA centroids; synthetic splice tests (17 randomized sites, seed 42, 5,304 samples) achieve **`AUROC = 0.9842`** under continuous Z-score ranking and **binary AUROC 0.8908** (Z ≥ 2.0, recall 0.8235, FPR 0.0420) from the same trace (`auroc_test_binary.py`); the old `0.5237` is retracted as unverifiable (see `METRICS_RECONCILIATION.md` §7).
- **Baselines & Hardware:** Shows conservative event rates on WikiSection vs. TextTiling, captures technical shifts in matched-budget tests ($K=13$), and runs on Intel Core i3 M 380 at `183.34 ms/chunk` mean (`p95 = 242.67 ms`, `0.1021 ms` vMF math overhead, `1513.1 MB` peak RSS; see `b11_matched_edge_metrics_report.txt`).

## 4. Scope & Limitations
Requires a `50–60` chunk warmup phase, evaluated primarily on composite corpora (`test_text.txt`), implementing a local semantic change detector rather than a full generative Active Inference agent.
- **Turn-Level Dialogue Segmentation vs. Continuous Stream Mode (Boundary Conditions):** vMF_PWPE is designed for long, continuous streams (warmup ≥ 20–50), where concentration κ reaches a quasi-stationary regime and tracks attractor density/collapse (e.g., Splice Test AUROC = 0.9806). On short, turn-level topic segmentation benchmarks with brief warmup (warmup = 3), κ grows monotonically across the dialogue, artificially inflating late-turn scores. On strict prior-only evaluation across 690 dialogues (TIAGE, n = 260, and DialSeg711, n = 430), unweighted baselines outperform vMF_PWPE:
  - **TIAGE (n = 260):** RollingZ_Cosine (Pₖ = 0.3788, F1 = 0.3571, AUROC = 0.6543) and Raw_EMA (Pₖ = 0.4366, AUROC = 0.5192) outperform vMF_PWPE (Pₖ = 0.4856, AUROC = 0.4134; Random Pₖ = 0.4530).
  - **DialSeg711 (n = 430):** RollingZ_Cosine (Pₖ = 0.3556, F1 = 0.4481, AUROC = 0.8263) and Raw_EMA (Pₖ = 0.4031, F1 = 0.3234, AUROC = 0.6981) outperform vMF_PWPE (Pₖ = 0.4731, AUROC = 0.4611; Random Pₖ = 0.4582).
  - **Architectural Takeaway:** This empirically confirms Reviewer Note N3 (unweighted centroid / adjacent cosine jump suffices for isolated turn-level topic shifts, whereas κ-weighted vMF_PWPE is specialized for continuous multi-turn state tracking).
  - **κ initialization (live vs. dialogue scripts):** `live_monitor_vmf.py` starts κ at 10⁶, while `eval_tiage_dialseg.py` initializes `running_vec` directly from `vecs[0]` (r₀ = 1.0, κ₀ ≈ 384). Both initialization schemes are reported explicitly; the dialogue results in §4 are produced with the dialogue-script initialization, not the live default.

## 5. Conclusion
Demonstrates lightweight (`0.41 ms` math) semantic change detection on legacy hardware, extended to **PROJECT_COMPASS_PROTOTYPE** and **BARCHER_GUARD** (`DOI: 10.5281/zenodo.24888062`).

*This audited report supersedes earlier draft conclusions as of December 7, 2026.*

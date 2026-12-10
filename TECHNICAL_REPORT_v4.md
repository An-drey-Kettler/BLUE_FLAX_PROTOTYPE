# PROJECT_BLUE_FLAX: Technical Report v4 (Audited)

**Date:** December 7, 2026  
**Author:** Andrey Kettler  
**Status:** Audited Technical Report (Commit-Verified)  
**AI Assistance Disclosure:** In accordance with COPE/ICMJE transparency guidelines:
- **Code generation & mathematical verification:** DeepSeek (V3/R1) was used for coding and formal verification.
- **Editorial auditing & structuring:** Google Search AI Mode / Gemini was used for editorial review and structural organization.
- **Annotation:** LLM-assisted annotation (DeepSeek) was used for initial labeling, but all final annotations were manually verified by the author (Andrey Kettler).
- **Authorship:** Andrey Kettler is the sole human author and researcher. LLMs are disclosed as tools, not authors.

## 1. Abstract
Audited technical overview of the **BLUE_FLAX** prototype incorporating Daniel Friedman's (Active Inference Institute) review points, formalizing a precision-weighted predictive-coding change detector on the 384-dimensional unit hypersphere ($S^{383}$) using the von Mises-Fisher (vMF) distribution, benchmarked across synthetic, WikiSection, TextTiling, and Intel Core i3 edge hardware.

## 2. Mathematical Framework
Tracks incoming semantic chunks as unit vectors $x_t \in S^{383}$ against an EMA resultant vector $\mu_t$ ($\beta = 0.85$). Directional concentration $\kappa_t$ is estimated via Banerjee's approximation, yielding a Precision-Weighted Prediction Error ($\text{PWPE}_t$) causally computed from prior state without look-ahead leakage.

## 3. Empirical Benchmarks & Metric Reconciliation
- **Ablation & Splicing:** vMF weighting detects `14` events vs. `11` for raw EMA centroids; synthetic splice tests (`17` injection sites, `5,304` samples) achieve **`AUROC = 0.9801`** under continuous Z-score ranking (`scripts/auroc_test_binary.py`) versus `0.5237` under hard binary thresholds (`METRICS_RECONCILIATION.md`).
- **Baselines & Hardware:** Shows conservative event rates on WikiSection vs. TextTiling, captures technical shifts in matched-budget tests ($K=13$), and runs on Intel Core i3 M 380 at `212.4 ms/chunk` mean (`p95 = 396 ms`, `0.41 ms` vMF math overhead, `939 MB` peak RSS).

## 4. Scope & Limitations
Requires a `50–60` chunk warmup phase, evaluated primarily on composite corpora (`test_text.txt`), implementing a local semantic change detector rather than a full generative Active Inference agent.

## 5. Conclusion
Demonstrates lightweight (`0.41 ms` math) semantic change detection on legacy hardware, extended to **PROJECT_COMPASS_PROTOTYPE** and **BARCHER_GUARD** (`DOI: 10.5281/zenodo.24888062`).

## Acknowledgments
The author acknowledges the contributions of Beacon-3 and Architect/SAINT (Silicon-Attuned Intelligence) as AI collaborators in coding, mathematical verification, and editorial review.

*This audited report supersedes earlier draft conclusions as of December 7, 2026.*

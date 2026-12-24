# Benchmark & Evaluation Scripts

This folder contains the benchmark and evaluation scripts used to produce the results reported in `BENCHMARK_REPORT.md` and `TECHNICAL_REPORT_v4.md`.

- `ablation_test.py` — Ablation test (vMF vs Raw Cosine).
- `auroc_test_binary.py` — AUROC/AUPRC splice test (continuous Z-score).
- `matched_budget_benchmark.py` — Matched alert budget comparison (vMF vs Sprung).
- `benchmark_comparison.py` — Original benchmark comparison (sprung vs vmf).
- `texttiling_baseline.py` — TextTiling baseline (boundary detection).
- `texttiling_wikisection.py` — TextTiling on WikiSection (ground truth).
- `edge_metrics_benchmark.py` — Edge hardware metrics (latency, throughput, memory).
- `eval_segmentation_pipeline.py` — Pk/WindowDiff evaluation.
- `synthetic_choi_generator.py` / `synthetic_choi_test.py` — Choi's synthetic dataset tests.
- `splice_test_generator.py` — Synthetic splice injection generator.
- `verify_letter03.py` / `verify_letter03_seeds.py` — Permutation test verification.
- `vmf_scorer.py` — Adapter for vMF as a scorer.
- `audit_b8_baselines.py` — B8 & B13 audit (bootstrap 95% CI + baselines for AUROC).
- `audit_b11_edge_matched.py` — B11 audit (matched pipeline edge metrics: mean/p50/p95/p99 latencies).
- `audit_matched_budget_fixed.py` — Fixed matched budget comparison (independent annotation, K=10).
- `audit_b9_b10_wikisection.py` — B9 & B10 audit (Pk/WindowDiff on 12 long WikiSection articles: Random, TextTiling, vMF).
- `audit_b14_item20.py` — Item 20 held-out + same-language donors (`raw_1..4.txt`, 4 Russian donors, randomized sites, entry Z alone): AUROC/AUPRC, entry/recovery/false alarms, per-document AUROC; writes `b14_item20_report.txt`.
- `eval_tiage_dialseg.py` — TIAGE & DIALSEG711 benchmark (Pk/WindowDiff/AUROC/F1 for vMF, Raw EMA, RollingZ, Random).
- `eval_tiage_dialseg_all_baselines.py` — TIAGE & DIALSEG711 extended benchmark (same + CUSUM, BOCPD); writes `TIAGE_DIALSEG_ALL_BASELINES_REPORT.txt`.
- `fetch_heldout.py` — Held-out dialogue pool fetcher (better_daily_dialog:test; overlap control vs old corpus).
- `build_blind_benchmark_set.py` — Builds the 125-dialogue held-out benchmark (50 calibration + 75 test: 25 gradual, 25 abrupt, 25 variance); writes ground truth + blind pack + secret key.
- `run_blind_benchmark.py` — Runs 5 methods (Raw EMA, vMF PWPE, RollingZ, CUSUM, BOCPD) at fixed 5% FPR; writes `HELDOUT_BLIND_BENCHMARK_REPORT.txt`.
- `compute_iaa_report.py` — Computes inter-annotator agreement (Cohen's κ, raw & harmonized) and onset accuracy; writes `INTERNAL_CONSISTENCY_REPORT.txt`.
- `test_wikisection.py` — WikiSection evaluation (San Sebastián, Hospers, Izium, Wallingford): document-start exclusion, one-to-one ±1 matching, dedup, final-chunk exclusion; writes `test_wikisection_report.txt`.

---
**Note:** All scripts use the same encoder (`paraphrase-multilingual-MiniLM-L12-v2`) and corpus (`test_text.txt`), unless otherwise specified.

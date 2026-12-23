# PHASE_EVENTS

This folder contains the telemetry and reports from the BLUE_FLAX_PROTOTYPE.

## Root Files
- `event_002_AXIS_DRIFT.txt` — vMF event report (axis drift).
- `event_003_RESONANT_LEAP.txt` — vMF event report (resonant leap).
- `event_006_RESONANT_LEAP.txt` — vMF event report (resonant leap).
- `event_012_RESONANT_LEAP.txt` — vMF event report (resonant leap).
- `event_013_RESONANT_LEAP.txt` — vMF event report (resonant leap).
- `live_vmf_global_chunk_report.txt` — vMF report (global Z-score, chunk mode).
- `live_vmf_global_report.txt` — vMF report (global Z-score, line mode).
- `live_vmf_report.txt` — vMF report (default, line mode).
- `live_vmf_rolling_chunk_report.txt` — vMF report (rolling Z-score, chunk mode).
- `live_vmf_test_text_report.txt` — vMF report (test corpus).
- `phase_events_report.txt` — v3 phase events report (stabilized signal).
- `spliced_report.txt` — vMF report (spliced corpus).
- `vmf_active_inference_report.txt` — v4 vMF Active Inference report.
- `wiki_report.txt` — vMF report (Wikipedia article "Artificial Intelligence", 19 events).

## BENCHMARKS/
- `ABLATION_TEST_VMF.txt` — Ablation test (vMF vs Raw Cosine).
- `ANNOTATION_DATA.md` — Manual annotation data (13 events + background).
- `ANNOTATION_RESULTS.md` — Manual validation results (10/13 true positives).
- `BENCHMARK_REPORT.md` — Full benchmark report (all sections).
- `EDGE_METRICS_REPORT.md` / `.txt` — Edge hardware metrics.
- `MATCHED_BUDGET_REPORT.md` / `.txt` — Matched alert budget comparison.
- `SPLICE_TEST_REPORT.md` — Synthetic splice test (success).
- `SPRUNG_vs_VMF.txt` — Baseline comparison (Sprung vs vMF).
- `auroc_test_binary_position_report.txt` — AUROC test (continuous).
- `auroc_test_position_report.txt` — AUROC test (binary).
- `spliced_report.txt` — Splice test raw log.
- `synthetic_choi_dataset.json` — Choi's synthetic dataset.
- `texttiling_boundaries.txt` — TextTiling boundaries.
- `validation_stats_test.txt` — Exploratory threshold-split validation log (`validation_stats.py`: Welch t = 25.09, p = 3.88e-24, Cohen's d = 1.99).
- `b8_bootstrap_baselines_report.txt` — B8 & B13 audit (1,000-resample bootstrap 95% CI + 3 baselines).
- `b11_matched_edge_metrics_report.txt` — B11 audit (matched pipeline): mean 192.61 ms, p95 330.97 ms, p99 481.66 ms, peak RSS 1,006.0 MB.
- - `b14_item20_report.txt` — Item 20: same-language Russian donors + held-out documents (`raw_1..4.txt`), randomized sites (seed 42), entry Z alone: AUROC 0.9976, AUPRC 0.7345 (109,548 samples, 272 positives); per-document AUROC 0.9966–0.9990; false alarms 2,694/109,276 (2.47%).
- `matched_budget_fixed_report.txt` — Matched budget comparison (independent annotation, K=10). vMF: Precision 0.80 / Recall 0.80 (8/10) vs Sprung 0.00 / 0.00 (0/10). **Note:** preliminary (N2: top-K by time, not by score).
- `wikisection_strict_pm1_report.txt` — WikiSection re-evaluation with strict ±1 chunk tolerance (San Sebastián: Precision 0.50, Recall 0.06). Dataset SHA256[:16]: f077654c7a2e8309.
- `wikisection_pk_windowdiff_report.txt` — B9 & B10 audit: Pk/WindowDiff on 12 long WikiSection articles. TextTiling Pk=0.39, vMF Pk=0.47, Random Pk=0.49.
- `TIAGE_DIALSEG_BENCHMARK_REPORT.txt` — TIAGE (n=260) & DialSeg711 (n=430) strict prior-only benchmark: vMF_PWPE (Pk=0.4856/0.4731), Raw_EMA (0.4366/0.4031), RollingZ_Cosine (0.3788/0.3556), Random (0.4530/0.4582); confirms N3 (vMF underperforms on short turn-level dialogues).
- `TIAGE_DIALSEG_ALL_BASELINES_REPORT.txt` — same with extended baselines CUSUM (Pk=0.3923/0.3769) and BOCPD (0.4378/0.4708); RollingZ_Cosine best on both corpora.
- `auroc_prior_only_report.txt` — AUROC/AUPRC after prior-only normalization (Item N6): AUROC 0.9806, AUPRC 0.2582.

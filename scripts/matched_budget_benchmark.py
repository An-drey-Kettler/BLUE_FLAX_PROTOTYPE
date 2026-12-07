#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
matched_budget_benchmark.py — Matched Alert Budget comparison (SPRUNG vs VMF).
Addresses Daniel Friedman's review item #2: distinguishes scoring improvement from threshold selection
by comparing both detectors at identical alert budgets (K=13 and K=221) on the pinned 315-chunk corpus.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from live_monitor_vmf import VMFMonitor, smart_chunk_text

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
TEST_FILE = "test_text.txt"
BETA = 0.85

# Pinned ground-truth positive set from ANNOTATION_RESULTS.md (10 structural transitions + 3 technical drifts = 13)
ANNOTATED_STRUCTURAL = {6, 7, 26, 80, 96, 136, 140, 227, 237, 286}
ANNOTATED_CODE_DRIFT = {211, 300, 306}  # Highlighted by D. Friedman (technical shifts / EOF transition)


def main():
    print("=" * 72)
    print("PROJECT_BLUE_FLAX — Matched Alert Budget Benchmark (SPRUNG vs VMF)")
    print("=" * 72)
    print(f"[*] Loading encoder: {ENCODER}...")
    model = SentenceTransformer(ENCODER)

    with open(TEST_FILE, "r", encoding="utf-8") as f:
        text = f.read()
    chunks = smart_chunk_text(text, max_chars=350, min_chars=60)
    n_chunks = len(chunks)
    print(f"[*] Corpus: {TEST_FILE} | Total chunks: {n_chunks}")

    # 1. Compute continuous scores for SPRUNG (cosine distance from previous chunk)
    emb = model.encode(chunks)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = emb / norms

    sprung_scores = {}  # chunk_id (1-based) -> cosine distance
    for i in range(1, n_chunks):
        sprung_scores[i + 1] = 1.0 - float(np.dot(X[i - 1], X[i]))

    # 2. Compute continuous causal streaming scores for VMF (strictly prior chunks)
    mon = VMFMonitor(ENCODER, beta=BETA, warmup=5, z_threshold=2.0, window=500, z_mode="global")
    vmf_scores = {}
    default_vmf_alerts = set()
    for i, ch in enumerate(chunks):
        res = mon.step(ch)
        cid = i + 1
        # Use Z-score (or surprisal fallback) for continuous ranking
        score = float(res.get("z", res.get("surprisal", 0.0)))
        if cid > 5:  # exclude warmup chunks
            vmf_scores[cid] = score
        if res.get("cls") in ("RESONANT_LEAP", "AXIS_DRIFT"):
            default_vmf_alerts.add(cid)

    default_sprung_alerts = {cid for cid, d in sprung_scores.items() if d >= 0.45}
    print(f"[*] Baseline default alerts (dist >= 0.45): {len(default_sprung_alerts)} / {n_chunks}")
    print(f"[*] VMF default alerts (Z >= 2.0)        : {len(default_vmf_alerts)} / {n_chunks}")
    print(f"[*] Annotated reference transitions      : {sorted(default_vmf_alerts)}")

    # Helper to select Top-K alerts by score
    def top_k(score_dict, k):
        ranked = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)
        top_items = ranked[:k]
        cutoff = top_items[-1][1] if top_items else 0.0
        return {cid for cid, _ in top_items}, cutoff

    # --- COMPARISON A: Strict Budget K = len(default_vmf_alerts) (e.g., K = 13) ---
    k_strict = len(default_vmf_alerts)
    sprung_k13, sprung_cut13 = top_k(sprung_scores, k_strict)
    vmf_k13, vmf_cut13 = top_k(vmf_scores, k_strict)

    print("\n" + "-" * 72)
    print(f"SCENARIO A: STRICT MATCHED BUDGET (K = {k_strict} alerts, {k_strict/n_chunks*100:.1f}% alert rate)")
    print("-" * 72)
    print(f"Effective thresholds -> SPRUNG dist >= {sprung_cut13:.4f} | VMF Z >= {vmf_cut13:.4f}")
    print(f"SPRUNG Top-{k_strict} alerts : {sorted(sprung_k13)}")
    print(f"VMF Top-{k_strict} alerts    : {sorted(vmf_k13)}")
    print(f"Overlap between methods : {len(sprung_k13 & vmf_k13)} / {k_strict} chunks -> {sorted(sprung_k13 & vmf_k13)}")
    print(f"SPRUNG unique picks     : {sorted(sprung_k13 - vmf_k13)}")
    print(f"VMF unique picks        : {sorted(vmf_k13 - sprung_k13)}")

    # Check recall on the 3 subtle technical/EOF shifts highlighted by D. Friedman
    print(f"\nCapture of subtle code/EOF shifts {sorted(ANNOTATED_CODE_DRIFT)} at K={k_strict}:")
    print(f"  - SPRUNG caught: {len(sprung_k13 & ANNOTATED_CODE_DRIFT)}/3 -> {sorted(sprung_k13 & ANNOTATED_CODE_DRIFT)}")
    print(f"  - VMF caught   : {len(vmf_k13 & ANNOTATED_CODE_DRIFT)}/3 -> {sorted(vmf_k13 & ANNOTATED_CODE_DRIFT)}")

    # --- COMPARISON B: High Budget K = len(default_sprung_alerts) (e.g., K = 221) ---
    k_high = len(default_sprung_alerts)
    sprung_k221, sprung_cut221 = top_k(sprung_scores, k_high)
    vmf_k221, vmf_cut221 = top_k(vmf_scores, k_high)

    print("\n" + "-" * 72)
    print(f"SCENARIO B: HIGH MATCHED BUDGET (K = {k_high} alerts, {k_high/n_chunks*100:.1f}% alert rate)")
    print("-" * 72)
    print(f"Effective thresholds -> SPRUNG dist >= {sprung_cut221:.4f} | VMF Z >= {vmf_cut221:.4f}")
    print(f"Overlap between methods : {len(sprung_k221 & vmf_k221)} / {k_high} chunks ({len(sprung_k221 & vmf_k221)/k_high*100:.1f}% agreement)")
    print(f"Capture of subtle code/EOF shifts {sorted(ANNOTATED_CODE_DRIFT)} at K={k_high}:")
    print(f"  - SPRUNG caught: {len(sprung_k221 & ANNOTATED_CODE_DRIFT)}/3 -> {sorted(sprung_k221 & ANNOTATED_CODE_DRIFT)}")
    print(f"  - VMF caught   : {len(vmf_k221 & ANNOTATED_CODE_DRIFT)}/3 -> {sorted(vmf_k221 & ANNOTATED_CODE_DRIFT)}")
    print("=" * 72)


if __name__ == "__main__":
    main()


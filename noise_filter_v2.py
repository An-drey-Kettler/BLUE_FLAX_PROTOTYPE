#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
noise_filter_v2.py — Adaptive noise suppression based on vMF precision (κ).
PROJECT_BLUE_FLAX | Architect & Operator
"""
import re
import numpy as np
from live_monitor_vmf import VMFMonitor, is_noise_line, smart_chunk_text

# ===== НАСТРОЙКИ =====
ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
KAPPA_LOW_RATIO = 0.8  # Порог: если κ < 80% от медианы, фильтр агрессивнее

def adaptive_filter(text, encoder_name=ENCODER):
    """Adaptive noise filter applied to lines BEFORE chunking.
    Returns (filtered_lines, filtered_indices, kappas, median_kappa)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    mon = VMFMonitor(encoder_name, beta=0.85, warmup=5, z_threshold=2.0, window=500, z_mode="global")

    # Single pass: collect kappa for every line
    print("[*] Pass 1: Collecting Kappa statistics...")
    kappas = []
    for ln in lines:
        res = mon.step(ln)
        kappas.append(res['kappa'])

    # Safe median: fallback if fewer than 6 lines
    if len(kappas) > 5:
        median_kappa = float(np.median(kappas[5:]))
    elif len(kappas) > 0:
        median_kappa = float(np.median(kappas))
    else:
        median_kappa = 0.0
    dynamic_threshold = median_kappa * KAPPA_LOW_RATIO
    print(f"[*] Median Kappa: {median_kappa:.1f}")
    print(f"[*] Dynamic Threshold (80%): {dynamic_threshold:.1f}")

    # Filter using the already-collected kappas (no second VMF pass)
    print("[*] Pass 2: Filtering...")
    filtered_lines = []
    filtered_indices = []
    for i, ln in enumerate(lines):
        if is_noise_line(ln):
            filtered_indices.append(i)
            continue
        if kappas[i] < dynamic_threshold and len(ln) < 30:
            filtered_indices.append(i)
            continue
        filtered_lines.append(ln)

    return filtered_lines, filtered_indices, kappas, median_kappa

if __name__ == "__main__":
    print("[*] Loading test text...")
    with open("test_text.2.txt", "r", encoding="utf-8") as f:
        text = f.read()

    # Adaptive filter BEFORE chunking (Item 32)
    filtered_lines, indices, kappas, med_k = adaptive_filter(text)

    filtered_text = "\n".join(filtered_lines)
    chunks = smart_chunk_text(filtered_text)

    print(f"[*] Total lines (after filter): {len(filtered_lines)}")
    print(f"[*] Filtered out lines: {len(indices)} ({len(indices) / max(1, len(kappas)) * 100:.1f}%)")
    print(f"[*] Total chunks (after chunking): {len(chunks)}")

    orig_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    print("\n[+] Filtered line indices (first 10):")
    for idx in indices[:10]:
        print(f"    Line {idx:03d}: {orig_lines[idx][:60]}...")    


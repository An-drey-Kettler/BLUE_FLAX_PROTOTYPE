#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
benchmark_comparison.py — Empirical benchmarking: sprung (fixed threshold) vs vmf (adaptive).
PROJECT_BLUE_FLAX | Architect & Operator
"""
import sys
import numpy as np
from sentence_transformers import SentenceTransformer
from live_monitor_sprung import is_noise_line  # используем общий фильтр шума
from live_monitor_vmf import VMFMonitor, smart_chunk_text

# ===== НАСТРОЙКИ =====
ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
TEST_FILE = "test_text.txt"
SPRUNG_THRESHOLD = 0.45   # базовый порог из sprung
VMF_Z_THRESHOLD = 2.0
BETA = 0.85

def run_benchmark():
    print(f"[*] Loading encoder: {ENCODER}...")
    model = SentenceTransformer(ENCODER)
    
    print(f"[*] Reading and chunking {TEST_FILE}...")
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        text = f.read()
    chunks = smart_chunk_text(text, max_chars=350, min_chars=60)
    
    # --- 1. SPRUNG (Фиксированный порог косинусного расстояния) ---
    print("[*] Running SPRUNG baseline (fixed threshold)...")
    emb = model.encode(chunks)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = emb / norms
    
    sprung_events = []
    for i in range(1, len(X)):
        dist = 1.0 - float(np.dot(X[i-1], X[i]))
        if dist >= SPRUNG_THRESHOLD:
            sprung_events.append(i + 1) # 1-based: номер входящего чанка (граница перед ним)
            
    # --- 2. VMF (Адаптивный Z-score + PWPE) ---
    print("[*] Running VMF adaptive radar (--chunk-mode --z-mode global)...")
    mon = VMFMonitor(ENCODER, beta=BETA, warmup=5, z_threshold=VMF_Z_THRESHOLD, window=500, z_mode="global")
    vmf_events = []
    
    for i, ch in enumerate(chunks):
        res = mon.step(ch)
        if res["cls"] in ("RESONANT_LEAP", "AXIS_DRIFT"):
            vmf_events.append(i + 1) # +1, так как mon.step нумерует с 1
            
    # --- 3. СРАВНЕНИЕ ---
    set_sprung = set(sprung_events)
    set_vmf = set(vmf_events)
    intersection = set_sprung.intersection(set_vmf)
    
    print("\n" + "="*50)
    print(" EMPIRICAL BENCHMARK: SPRUNG vs VMF")
    print("="*50)
    print(f"Total chunks:              {len(chunks)}")
    print(f"Sprung events (dist>={SPRUNG_THRESHOLD}): {len(sprung_events)}")
    print(f"VMF events (Z>={VMF_Z_THRESHOLD}):    {len(vmf_events)}")
    print(f"Intersection (both agree): {len(intersection)}")
    print("-" * 50)
    
    print("\n[+] Events detected by BOTH (High Confidence):")
    if intersection:
        for idx in sorted(list(intersection)):
            print(f"    Chunk {idx:03d}: {chunks[idx-1][:80]}...")
    else:
        print("    None.")
        
    print("\n[-] Events detected ONLY by SPRUNG (Fixed threshold missed by vMF):")
    only_sprung = set_sprung - set_vmf
    if only_sprung:
        for idx in sorted(list(only_sprung)):
            print(f"    Chunk {idx:03d}")
    else:
        print("    None.")
        
    print("\n[+] Events detected ONLY by VMF (Adaptive precision caught):")
    only_vmf = set_vmf - set_sprung
    if only_vmf:
        for idx in sorted(list(only_vmf)):
            print(f"    Chunk {idx:03d}")
    else:
        print("    None.")
        
    print("\n" + "="*50)
    print("Benchmark complete. Ready for technical report.")

if __name__ == "__main__":
    run_benchmark()


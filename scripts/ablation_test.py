#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ablation_test.py — Ablation: vMF PWPE (with kappa) vs Raw Cosine (no kappa).
PROJECT_BLUE_FLAX | Architect & Operator
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from live_monitor_vmf import smart_chunk_text

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
TEST_FILE = "test_text.txt"
BETA = 0.85
Z_THRESHOLD = 2.0
WARMUP = 5

def kappa_safe(R, d=384):
    R = float(np.clip(R, 1e-4, 0.9999))
    denom = max(1.0 - R * R, 1e-6)
    return float(min((R * (d - R * R)) / denom, 1e6))

def run_ablation():
    print(f"[*] Loading encoder: {ENCODER}...")
    model = SentenceTransformer(ENCODER)
    
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        text = f.read()
    chunks = smart_chunk_text(text)
    print(f"[*] Chunks: {len(chunks)}")
    
    emb = model.encode(chunks)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = emb / norms
    
    # --- VMF (с kappa) ---
    vmf_pwpe = np.zeros(len(X))
    vmf_kappa = np.zeros(len(X))
    running = X[0].copy()
    R = np.linalg.norm(running)
    vmf_kappa[0] = kappa_safe(R)
    
    for i in range(1, len(X)):
        mu = running / (np.linalg.norm(running) + 1e-12)
        drift = 1.0 - float(np.dot(mu, X[i]))
        vmf_pwpe[i] = vmf_kappa[i-1] * drift
        running = BETA * running + (1.0 - BETA) * X[i]
        R = np.linalg.norm(running)
        vmf_kappa[i] = kappa_safe(R)
        
    # --- RAW (без kappa, просто косинусное расстояние) ---
    raw_drift = np.zeros(len(X))
    running = X[0].copy()
    
    for i in range(1, len(X)):
        mu = running / (np.linalg.norm(running) + 1e-12)
        raw_drift[i] = 1.0 - float(np.dot(mu, X[i]))
        running = BETA * running + (1.0 - BETA) * X[i]
        
    # --- Z-оценки и события ---
    def get_events(signal, z_thresh=Z_THRESHOLD, warmup=WARMUP):
        mean = np.mean(signal[warmup:])
        std = np.std(signal[warmup:]) + 1e-8
        z = (signal - mean) / std
        return [i for i in range(warmup, len(signal)) if z[i] >= z_thresh]
        
    vmf_events = get_events(vmf_pwpe)
    raw_events = get_events(raw_drift)
    
    set_vmf = set(vmf_events)
    set_raw = set(raw_events)
    intersection = set_vmf.intersection(set_raw)
    
    print("\n" + "="*50)
    print(" ABLATION TEST: VMF (with κ) vs RAW COSINE (no κ)")
    print("="*50)
    print(f"VMF events (Z>={Z_THRESHOLD}):  {len(vmf_events)}")
    print(f"Raw events (Z>={Z_THRESHOLD}):  {len(raw_events)}")
    print(f"Intersection:                  {len(intersection)}")
    
    print("\n[+] Events detected ONLY by VMF:")
    only_vmf = set_vmf - set_raw
    if only_vmf:
        for idx in sorted(list(only_vmf)):
            print(f"    Chunk {idx:03d}")
    else:
        print("    None.")
        
    print("\n[+] Events detected ONLY by RAW:")
    only_raw = set_raw - set_vmf
    if only_raw:
        for idx in sorted(list(only_raw)):
            print(f"    Chunk {idx:03d}")
    else:
        print("    None.")

if __name__ == "__main__":
    run_ablation()


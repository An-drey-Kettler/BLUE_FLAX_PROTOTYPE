#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_for_annotation.py — exports vMF events and random baselines for manual labeling.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from live_monitor_vmf import VMFMonitor, smart_chunk_text

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
TEST_FILE = "How_can_we_help_Gavin_Wood.txt" # или test_text.txt
OUT_FILE = "ANNOTATION_DATA.txt"

def main():
    print(f"[*] Loading encoder: {ENCODER}...")
    model = SentenceTransformer(ENCODER)
    
    print(f"[*] Chunking {TEST_FILE}...")
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        text = f.read()
    chunks = smart_chunk_text(text, max_chars=350, min_chars=60)
    
    print("[*] Running VMF monitor...")
    mon = VMFMonitor(ENCODER, beta=0.85, warmup=5, z_threshold=2.0, window=500, z_mode="global")
    
    results = []
    for i, ch in enumerate(chunks):
        res = mon.step(ch)
        res["text"] = ch
        results.append(res)
        
    # Отбираем события
    events = [r for r in results if r["cls"] in ("RESONANT_LEAP", "AXIS_DRIFT")]
    
    # Отбираем фон (каждый 20-й чанк, который не событие)
    background = [r for r in results if r["cls"] not in ("RESONANT_LEAP", "AXIS_DRIFT")]
    sampled_bg = background[::20] # берем каждый 20-й
    
    print(f"[*] Total events: {len(events)}")
    print(f"[*] Total background sampled: {len(sampled_bg)}")
    
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write("=== ANNOTATION DATA: VMF EVENTS & BACKGROUND ===\n\n")
        f.write("--- DETECTED EVENTS (Require Manual Verification) ---\n")
        for r in events:
            text_preview = r["text"].replace("\n", " ")[:150]
            f.write(f"[EVENT {r['idx']:03d}] Class: {r['cls']} | Z: {r['z']:.2f} | Kappa: {r['kappa']:.1f} | Drift: {r['drift']:.4f}\n")
            f.write(f"  TEXT: {text_preview}...\n\n")
            
        f.write("\n--- BACKGROUND SAMPLES (Expected NORMAL) ---\n")
        for r in sampled_bg:
            text_preview = r["text"].replace("\n", " ")[:150]
            f.write(f"[BG {r['idx']:03d}] Class: {r['cls']} | Z: {r['z']:.2f} | Kappa: {r['kappa']:.1f} | Drift: {r['drift']:.4f}\n")
            f.write(f"  TEXT: {text_preview}...\n\n")
            
    print(f"[*] Data exported to {OUT_FILE}")

if __name__ == "__main__":
    main()


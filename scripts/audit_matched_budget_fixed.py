#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/audit_matched_budget_fixed.py — Fixed Matched Budget Comparison (Item 4).
Uses INDEPENDENT annotation from ANNOTATION_RESULTS.md (10 true positives),
not vMF's own alerts.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from live_monitor_vmf import VMFMonitor, smart_chunk_text

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
TEST_FILE = "test_text.txt"
SPRUNG_THRESHOLD = 0.45
VMF_Z_THRESHOLD = 2.0
BETA = 0.85

# Independent annotation from ANNOTATION_RESULTS.md (10 true positives)
ANNOTATED_TRUE_POSITIVES = [80, 140, 209, 227, 237, 239, 304, 306, 136, 238]

def main():
    print("[*] Loading encoder...")
    model = SentenceTransformer(ENCODER, device="cpu", local_files_only=True)
    
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        text = f.read()
    chunks = smart_chunk_text(text)
    print(f"[*] Total chunks: {len(chunks)}")
    
    # vMF events
    print("[*] Running vMF...")
    mon = VMFMonitor(model, beta=BETA, warmup=5, z_threshold=VMF_Z_THRESHOLD, window=500, z_mode="global")
    vmf_events = []
    for i, ch in enumerate(chunks):
        res = mon.step(ch)
        if res["cls"] in ("RESONANT_LEAP", "AXIS_DRIFT"):
            vmf_events.append(i)
            
    # Sprung events (adjacent cosine >= 0.45)
    print("[*] Running Sprung...")
    emb = model.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
    sprung_events = []
    for i in range(1, len(emb)):
        dist = 1.0 - float(np.dot(emb[i-1], emb[i]))
        if dist >= SPRUNG_THRESHOLD:
            sprung_events.append(i)
            
    # Matched budget: take top-K from each (K = len(ANNOTATED_TRUE_POSITIVES))
    K = len(ANNOTATED_TRUE_POSITIVES)
    vmf_top = sorted(vmf_events)[:K]  # TODO: replace with top-K by score (N2)
    sprung_top = sorted(sprung_events)[:K]  # TODO: replace with top-K by score (N2)
    
    # Precision/Recall against annotated true positives
    def pr(events, true_positives, tol=2):
        tp = sum(1 for e in events if any(abs(e - t) <= tol for t in true_positives))
        p = tp / len(events) if events else 0.0
        r = tp / len(true_positives) if true_positives else 0.0
        return p, r, tp
        
    vmf_p, vmf_r, vmf_tp = pr(vmf_top, ANNOTATED_TRUE_POSITIVES)
    sprung_p, sprung_r, sprung_tp = pr(sprung_top, ANNOTATED_TRUE_POSITIVES)
    
    print("\n" + "="*60)
    print(" FIXED MATCHED BUDGET COMPARISON (K={})".format(K))
    print("="*60)
    print(f"Annotated True Positives: {ANNOTATED_TRUE_POSITIVES}")
    print(f"\nvMF Top-{K}: {vmf_top}")
    print(f"  Precision: {vmf_p:.2f}, Recall: {vmf_r:.2f}, TP: {vmf_tp}/{K}")
    print(f"\nSprung Top-{K}: {sprung_top}")
    print(f"  Precision: {sprung_p:.2f}, Recall: {sprung_r:.2f}, TP: {sprung_tp}/{K}")
    print("="*60)

if __name__ == "__main__":
    main()


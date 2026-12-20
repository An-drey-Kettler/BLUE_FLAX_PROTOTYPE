#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
synthetic_choi_test.py — Tests vMF monitor on synthetic Choi dataset.
PROJECT_BLUE_FLAX | Architect & Operator
"""
import json
import numpy as np
from live_monitor_vmf import VMFMonitor, smart_chunk_text

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
DATASET_FILE = "synthetic_choi_dataset.json"

def main():
    print(f"[*] Loading dataset: {DATASET_FILE}...")
    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    
    print(f"[*] Total documents: {len(dataset)}")
    
    # Evaluate ALL documents
    all_precisions, all_recalls, all_eligible = [], [], []
    for doc in dataset:
        sentences = doc["sentences"]
        true_boundaries = doc["boundaries"]
        chunks = sentences

        mon = VMFMonitor(ENCODER, beta=0.85, warmup=2, z_threshold=2.0, window=500, z_mode="global")
        detected_events = []
        for i, ch in enumerate(chunks):
            res = mon.step(ch)
            if res["cls"] in ("RESONANT_LEAP", "AXIS_DRIFT"):
                detected_events.append(i)

        # Eligible boundaries: exclude 0 (document start) and any boundary < first Z (warmup + 3)
        first_z = 2 + 3  # warmup + 3 (len(hist) >= 3)
        eligible = [tb for tb in true_boundaries if tb > 0 and tb >= first_z]
        matches = sum(1 for tb in eligible if any(abs(ev - tb) <= 1 for ev in detected_events))

        prec = matches / len(detected_events) if detected_events else 0.0
        rec = matches / len(eligible) if eligible else 0.0
        all_precisions.append(prec)
        all_recalls.append(rec)
        all_eligible.append(len(eligible))

        print(f"[{doc['id']}] sentences={len(sentences)} events={len(detected_events)} eligible={len(eligible)} matches={matches} P={prec:.2f} R={rec:.2f}")

    print("\n" + "="*50)
    print(" SEGMENTATION TEST RESULTS (ALL DOCUMENTS)")
    print("="*50)
    print(f"Documents evaluated: {len(dataset)}")
    print(f"Total eligible boundaries: {sum(all_eligible)}")
    print(f"Mean Precision: {np.mean(all_precisions):.2f}")
    print(f"Mean Recall: {np.mean(all_recalls):.2f}")

if __name__ == "__main__":
    main()


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_wikisection.py — Test vMF segmentation on WikiSection dataset.
PROJECT_BLUE_FLAX | Architect & Operator
"""
import json
import numpy as np
from live_monitor_vmf import VMFMonitor, smart_chunk_text

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
DATASET_FILE = "wikisection_en_city_train.json"

def load_articles(filepath, limit=5):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data[:limit]

def char_offset_to_chunk_index(chunks, char_offset):
    """Находит индекс чанка, в котором находится данный символ."""
    current_len = 0
    for i, ch in enumerate(chunks):
        if current_len + len(ch) > char_offset:
            return i
        current_len += len(ch) + 1  # +1 за пробел/перенос
    return len(chunks) - 1

def main():
    print(f"[*] Loading {DATASET_FILE}...")
    articles = load_articles(DATASET_FILE, limit=5)
    print(f"[*] Loaded {len(articles)} articles")
    
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(ENCODER)
    
    for art in articles:
        title = art.get("title", "Unknown")
        text = art["text"]
        annotations = art.get("annotations", [])
        
        print(f"\n[*] Article: {title}")
        print(f"    Text length: {len(text)} chars")
        print(f"    Sections: {len(annotations)}")
        
        chunks = smart_chunk_text(text)
        print(f"    Chunks: {len(chunks)}")
        
        if len(chunks) < 10:
            print("    Too short, skipping.")
            continue
            
        # Прогоняем vMF
        mon = VMFMonitor(model, beta=0.85, warmup=5, z_threshold=2.0, window=500, z_mode="global")
        events = []
        for i, ch in enumerate(chunks):
            res = mon.step(ch)
            if res["cls"] in ("RESONANT_LEAP", "AXIS_DRIFT"):
                events.append(i)

        # Exclude the final chunk artifact (document end is not a boundary)
        events = [ev for ev in events if ev != len(chunks) - 1]
                
        # Переводим истинные границы в индексы чанков
        true_boundaries = []
        for ann in annotations:
            begin = ann.get("begin", 0)
            idx = char_offset_to_chunk_index(chunks, begin)
            if idx == 0:
                continue  # exclude document start (chunk index 0)
            true_boundaries.append(idx)
        true_boundaries = sorted(set(true_boundaries))  # deduplicate (e.g. [9,9] -> [9])
            
        # Сравниваем
        print(f"    vMF events: {len(events)} (indices: {events})")
        print(f"    True boundaries: {len(true_boundaries)} (indices: {true_boundaries[:10]}...)")
        
        # One-to-one matching within ±1: each event matches at most one true boundary,
        # each true boundary matches at most one event.
        matched_events = set()
        matched_trues = set()
        for ev in events:
            for tb in true_boundaries:
                if abs(ev - tb) <= 1 and ev not in matched_events and tb not in matched_trues:
                    matched_events.add(ev)
                    matched_trues.add(tb)
                    break
        true_hits = len(matched_events)
        matched_true = len(matched_trues)
        precision = true_hits / len(events) if events else 0.0
        recall = matched_true / len(true_boundaries) if true_boundaries else 0.0
        
        print(f"    Precision: {precision:.2f}, Recall: {recall:.2f}")

if __name__ == "__main__":
    main()


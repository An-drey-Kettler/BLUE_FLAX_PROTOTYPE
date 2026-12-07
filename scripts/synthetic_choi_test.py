#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
synthetic_choi_test.py — Tests vMF monitor on synthetic Choi dataset.
PROJECT_BLUE_FLAX | Architect & Operator
"""
import json
from live_monitor_vmf import VMFMonitor, smart_chunk_text

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
DATASET_FILE = "synthetic_choi_dataset.json"

def main():
    print(f"[*] Loading dataset: {DATASET_FILE}...")
    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    
    print(f"[*] Total documents: {len(dataset)}")
    
    # Берем первый документ для теста
    doc = dataset[0]
    sentences = doc["sentences"]
    true_boundaries = doc["boundaries"]
    
    print(f"[*] Document: {doc['id']}")
    print(f"[*] Sentences: {len(sentences)}")
    print(f"[*] True boundaries (sentence indices): {true_boundaries}")
    
    # Склеиваем предложения в один текст
    text = " ".join(sentences)
    print(f"[*] Combined text length: {len(text)} chars")
    
    # Чанкуем (используем smart_chunk_text, но с маленькими чанками, чтобы не потерять границы)
    # Для коротких текстов лучше использовать каждое предложение как чанк
    chunks = sentences
    print(f"[*] Using {len(chunks)} chunks (one per sentence)")
    
    # Инициализируем монитор
    print("[*] Running VMF monitor...")
    mon = VMFMonitor(ENCODER, beta=0.85, warmup=2, z_threshold=2.0, window=500, z_mode="global")
    
    detected_events = []
    for i, ch in enumerate(chunks):
        res = mon.step(ch)
        if res["cls"] in ("RESONANT_LEAP", "AXIS_DRIFT"):
            detected_events.append(i)
            
    print(f"\n[*] Detected events (chunk indices): {detected_events}")
    print(f"[*] True boundaries (chunk indices): {true_boundaries}")
    
    # Сравниваем
    print("\n" + "="*50)
    print(" SEGMENTATION TEST RESULTS")
    print("="*50)
    
    # Простое сопоставление: если событие попало в окно +/- 1 от границы, считаем совпадением
    matches = 0
    for tb in true_boundaries:
        if any(abs(ev - tb) <= 1 for ev in detected_events):
            matches += 1
            
    print(f"True boundaries: {len(true_boundaries)}")
    print(f"Detected events: {len(detected_events)}")
    print(f"Matches (within +/-1 chunk): {matches}")
    print(f"Precision: {matches / len(detected_events) if detected_events else 0:.2f}")
    print(f"Recall: {matches / len(true_boundaries) if true_boundaries else 0:.2f}")

if __name__ == "__main__":
    main()


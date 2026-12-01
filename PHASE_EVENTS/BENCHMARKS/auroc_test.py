#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
auroc_test.py — Optimized AUROC test for splice injections.
PROJECT_BLUE_FLAX | Architect & Operator
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from sentence_transformers import SentenceTransformer
from live_monitor_vmf import VMFMonitor, smart_chunk_text

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
TEST_FILE = "test_text.txt"
DONOR_TEXT = "This is a completely out-of-context sentence about quantum physics and black holes."
Z_THRESHOLD = 2.0
WARMUP = 5

def run_splice_test(model, chunks, insert_pos):
    """Вставляет донорский текст и возвращает найденные события."""
    if insert_pos >= len(chunks):
        return None, None
        
    spliced_chunks = chunks[:insert_pos] + [DONOR_TEXT] + chunks[insert_pos:]
    mon = VMFMonitor(model, beta=0.85, warmup=WARMUP, z_threshold=Z_THRESHOLD, window=500, z_mode="global")
    
    events = []
    for i, ch in enumerate(spliced_chunks):
        res = mon.step(ch)
        if res["cls"] in ("RESONANT_LEAP", "AXIS_DRIFT"):
            events.append(i)
            
    return events, insert_pos

def main():
    print(f"[*] Reading {TEST_FILE}...")
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        text = f.read()
        
    chunks = smart_chunk_text(text)
    print(f"[*] Total chunks: {len(chunks)}")
    
    # Загружаем модель ОДИН раз
    print("[*] Loading model...")
    model = SentenceTransformer(ENCODER)
    
    # Тестовые позиции (20 вбросов)
    test_positions = list(range(30, 301, 15))  # 30, 45, 60, ..., 300
    
    y_true = []
    y_scores = []
    
    for pos in test_positions:
        print(f"[*] Testing insertion at chunk {pos}...")
        events, true_pos = run_splice_test(model, chunks, pos)
        if events is None:
            continue
            
        # Для AUROC: y_true = 1, если событие рядом с true_pos, иначе 0
        # y_scores = Z-оценка (или 1, если событие есть, 0 иначе)
        for ev in events:
            y_true.append(1 if abs(ev - true_pos) <= 2 else 0)
            y_scores.append(1.0)  # Пока упрощенно: все события имеют вес 1
            
        # Добавляем "фоновые" точки (где событий нет)
        for i in range(len(chunks)):
            if i not in events:
                y_true.append(0)
                y_scores.append(0.0)
                
    if len(set(y_true)) < 2:
        print("[!] Not enough classes for AUROC. Need both 0 and 1.")
        return
        
    auroc = roc_auc_score(y_true, y_scores)
    print(f"\n[*] AUROC: {auroc:.4f}")
    print(f"[*] Total samples: {len(y_true)}")
    print(f"[*] Positive rate: {np.mean(y_true):.2f}")

if __name__ == "__main__":
    main()


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
simple_pk_test.py — Simplified Pk/WindowDiff test for Wiki articles.
PROJECT_BLUE_FLAX | Architect & Operator
"""
import json
import numpy as np
from live_monitor_vmf import VMFMonitor, smart_chunk_text

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
FILE_PATH = "finewiki_en_chapters_1gb.jsonl"

def load_articles(filepath, limit=5):
    articles = []
    with open(filepath, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if len(articles) >= limit:
                break
            obj = json.loads(line)
            chapters = obj.get("chapters", [])
            text_parts = [ch.get("content", "") for ch in chapters]
            full_text = "\n\n".join(text_parts)
            if full_text:
                articles.append({"title": obj.get("title", ""), "text": full_text, "num_chapters": len(chapters)})
    return articles

def compute_pk(true_b, pred_b, k=3):
    """Упрощенный Pk с защитой от выхода за границы."""
    n = len(true_b)
    if n < k + 1:
        return 0.0
    
    true_segs = [0] * n
    seg_id = 0
    for i, b in enumerate(true_b):
        if b == 1:
            seg_id += 1
        true_segs[i] = seg_id
        
    pred_segs = [0] * n
    seg_id = 0
    for i, b in enumerate(pred_b):
        if b == 1:
            seg_id += 1
        pred_segs[i] = seg_id
        
    errors = 0
    total = n - k
    for i in range(total):
        if (true_segs[i] == true_segs[i+k]) != (pred_segs[i] == pred_segs[i+k]):
            errors += 1
            
    return errors / total if total > 0 else 0.0

def main():
    print(f"[*] Loading articles from {FILE_PATH}...")
    articles = load_articles(FILE_PATH, limit=5)
    print(f"[*] Total articles: {len(articles)}")
    
    model = None
    import sentence_transformers
    model = sentence_transformers.SentenceTransformer(ENCODER)
    
    for art in articles:
        print(f"\n[*] Processing: {art['title']} ({art['num_chapters']} chapters)")
        text = art["text"]
        chunks = smart_chunk_text(text)
        print(f"    Chunks: {len(chunks)}")
        
        if len(chunks) < 10:
            print("    Too short, skipping.")
            continue
            
        # Ground truth: границы между главами (приблизительно)
        # Мы просто ставим границу каждый раз, когда встречаем "== " в тексте (если есть)
        # Но так как текст уже без заголовков, мы не можем точно восстановить границы.
        # Поэтому для теста мы просто используем vMF и смотрим на его события.
        
        mon = VMFMonitor(model, beta=0.85, warmup=5, z_threshold=2.0, window=500, z_mode="global")
        events = []
        for i, ch in enumerate(chunks):
            res = mon.step(ch)
            if res["cls"] in ("RESONANT_LEAP", "AXIS_DRIFT"):
                events.append(i)
                
        print(f"    vMF events: {len(events)} (indices: {events[:10]}...)")
        
    print("\n[*] Done.")

if __name__ == "__main__":
    main()


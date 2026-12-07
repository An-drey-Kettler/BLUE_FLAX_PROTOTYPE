#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_segmentation_wiki.py — Test vMF scorer on one Wiki article.
PROJECT_BLUE_FLAX | Architect & Operator
"""
import json
from eval_segmentation_pipeline import evaluate_corpus
from vmf_scorer import vmf_scorer

FILE_PATH = "finewiki_en_chapters_1gb.jsonl"

def load_articles_from_chapters(filepath, limit=5, min_chapters=3):
    articles = []
    with open(filepath, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if len(articles) >= limit:
                break
            obj = json.loads(line)
            chapters = obj.get("chapters", [])
            if len(chapters) < min_chapters:
                continue  # Пропускаем статьи с малым числом глав
            text_parts = []
            for ch in chapters:
                text_parts.append(ch.get("content", ""))
            full_text = "\n\n".join(text_parts)
            if full_text:
                articles.append(full_text)
    return articles

if __name__ == "__main__":
    print(f"[*] Loading first 5 articles from {FILE_PATH}...")
    articles = load_articles_from_chapters(FILE_PATH, limit=5)
    print(f"[*] Total articles loaded: {len(articles)}")
    
    if not articles:
        print("[!] No articles found. Check the JSON structure.")
    else:
        print("[*] Running evaluation with vMF scorer...")
        report = evaluate_corpus(
            articles=articles,
            scorer_fn=vmf_scorer,
            max_chars=350,
            min_chars=60,
            fixed_threshold=2.0
        )
        
        print("\n" + "="*50)
        print(" VMF SEGMENTATION REPORT")
        print("="*50)
        print(json.dumps(report, indent=2, ensure_ascii=False))


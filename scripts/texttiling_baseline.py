#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
texttiling_baseline.py — TextTiling baseline for segmentation comparison.
PROJECT_BLUE_FLAX | Architect & Operator
"""
import nltk
from nltk.tokenize import TextTilingTokenizer
import json

# Настройки
TEST_FILE = "test_text.txt"

def main():
    print(f"[*] Loading {TEST_FILE}...")
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        text = f.read()
    
    tt = TextTilingTokenizer()
    print("[*] Running TextTiling...")
    try:
        if "\n\n" not in text:
            text = text.replace(". ", ".\n\n")
            
        segments = tt.tokenize(text)
        print(f"[*] TextTiling detected {len(segments)} segments.")
        
        # Сохраняем границы как кумулятивную длину сегментов
        with open("texttiling_boundaries.txt", "w", encoding="utf-8") as f:
            total = 0
            for i, seg in enumerate(segments[:-1]): # Последний сегмент не дает границу
                total += len(seg)
                f.write(f"{total}\n")
        print("[*] Boundaries saved to texttiling_boundaries.txt")
        
    except Exception as e:
        print(f"[!] TextTiling failed: {e}")
        
if __name__ == "__main__":
    main()


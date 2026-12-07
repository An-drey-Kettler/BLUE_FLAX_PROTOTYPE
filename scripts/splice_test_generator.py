#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
splice_test_generator.py — Generates a synthetic labelled dataset by inserting out-of-context chunks.
PROJECT_BLUE_FLAX | Architect & Operator
"""
import random
from live_monitor_vmf import smart_chunk_text

# Настройки
SOURCE_FILE = "test_text.txt"
DONOR_TEXT = "This is a completely out-of-context sentence about quantum physics and black holes. It has nothing to do with the current dialogue."
INSERT_POSITION = 150  # После какого чанка вставить
OUTPUT_FILE = "spliced_test.txt"

def main():
    print(f"[*] Reading source file: {SOURCE_FILE}...")
    with open(SOURCE_FILE, "r", encoding="utf-8") as f:
        text = f.read()
    
    chunks = smart_chunk_text(text)
    print(f"[*] Original chunks: {len(chunks)}")
    
    # Используем локальную переменную
    pos = INSERT_POSITION
    if pos >= len(chunks):
        print(f"[!] Position {pos} is out of bounds. Using middle.")
        pos = len(chunks) // 2
        
    # Собираем обратно, но с вставкой
    spliced_chunks = []
    for i, ch in enumerate(chunks):
        spliced_chunks.append(ch)
        if i == pos:
            spliced_chunks.append(DONOR_TEXT)
            
    # Сохраняем
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n\n".join(spliced_chunks))
        
    print(f"[*] Spliced text saved to {OUTPUT_FILE}")
    print(f"[*] Donor text inserted after chunk {pos}.")
    print(f"[*] Expected anomaly location: chunk {pos + 1}")

if __name__ == "__main__":
    main()


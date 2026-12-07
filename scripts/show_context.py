#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""show_context.py — print specific chunks for manual validation."""
import re

MAX_CHARS, MIN_CHARS = 350, 60
WANTED = [303, 304, 305, 236, 237, 238]

def smart_chunk_text(text, max_chars=MAX_CHARS, min_chars=MIN_CHARS):
    sentences = re.split(r'(?<=[.!?…])\s+|\n+', text.strip())
    chunks, cur = [], ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(cur) + len(s) + 1 <= max_chars:
            cur = f"{cur} {s}".strip()
        else:
            if len(cur) >= min_chars:
                chunks.append(cur)
            cur = s
    if len(cur) >= min_chars:
        chunks.append(cur)
    return chunks

with open("test_text.txt", "r", encoding="utf-8") as f:
    chunks = smart_chunk_text(f.read())

print(f"[*] Total chunks: {len(chunks)}\n")
for i in WANTED:
    if i < len(chunks):
        print(f"===== CHUNK {i} ({len(chunks[i])} chars) =====")
        print(chunks[i])
        print()


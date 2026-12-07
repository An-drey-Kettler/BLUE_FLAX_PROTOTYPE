#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
texttiling_wikisection.py — TextTiling on WikiSection with ground truth (1-to-1 matching).
PROJECT_BLUE_FLAX | Architect & Operator
"""
import json
from nltk.tokenize import TextTilingTokenizer

DATASET_FILE = "wikisection_en_city_train.json"
LIMIT = 5
TOLERANCE_CHARS = 500  # ~2 чанка (сопоставимо с +/- 2 чанка для vMF)


def main():
    print(f"[*] Loading {DATASET_FILE}...")
    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    articles = data[:LIMIT]
    tt = TextTilingTokenizer()

    for art in articles:
        title = art.get("title", "Unknown")
        orig_text = art["text"]
        annotations = art.get("annotations", [])

        # Внутренние истинные границы (исключаем начало текста begin == 0)
        true_bounds = [ann["begin"] for ann in annotations if ann.get("begin", 0) > 0]

        print(f"\n[*] Article: {title}")
        print(f"    Text length: {len(orig_text)} chars")
        print(f"    Internal true boundaries: {len(true_bounds)}")

        # Подготавливаем текст для TextTiling с сохранением обратной проекции смещений
        added_newlines = "\n\n" not in orig_text
        proc_text = orig_text.replace(". ", ".\n\n") if added_newlines else orig_text

        try:
            segments = tt.tokenize(proc_text)
            print(f"    TextTiling segments: {len(segments)}")

            # Считаем границы в шкале исходного текста
            tt_bounds = []
            total = 0
            for seg in segments[:-1]:
                clean_seg = seg.replace(".\n\n", ". ") if added_newlines else seg
                total += len(clean_seg)
                tt_bounds.append(total)

            # Взаимно-однозначный (1-to-1) матчинг в пределах +/- TOLERANCE_CHARS
            matched_true = set()
            matched_pred = 0
            for ttb in tt_bounds:
                candidates = [
                    idx for idx, tb in enumerate(true_bounds)
                    if idx not in matched_true and abs(tb - ttb) <= TOLERANCE_CHARS
                ]
                if candidates:
                    best_idx = min(candidates, key=lambda idx: abs(true_bounds[idx] - ttb))
                    matched_true.add(best_idx)
                    matched_pred += 1

            precision = matched_pred / len(tt_bounds) if tt_bounds else 0.0
            recall = len(matched_true) / len(true_bounds) if true_bounds else 0.0
            print(f"    1-to-1 Matches: {matched_pred} (pred={len(tt_bounds)}, true={len(true_bounds)})")
            print(f"    Precision: {precision:.2f}, Recall: {recall:.2f}")

        except Exception as e:
            print(f"    [!] TextTiling failed: {e}")


if __name__ == "__main__":
    main()


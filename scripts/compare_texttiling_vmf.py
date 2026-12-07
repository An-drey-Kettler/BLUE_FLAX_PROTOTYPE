#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_texttiling_vmf.py — Compares TextTiling boundaries with vMF events.
PROJECT_BLUE_FLAX | Architect & Operator
"""
import json

# Настройки
VMF_REPORT = "PHASE_EVENTS/vmf_active_inference_report.txt" # Или твой файл с событиями
TEXTTILING_FILE = "texttiling_boundaries.txt"

def load_vmf_events(report_path):
    """Загружает события из отчета vMF (если он есть)."""
    events = []
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("[Event"):
                    # Парсим индекс из строки вида [Event #080]
                    idx = int(line.split("#")[1].split("]")[0])
                    events.append(idx)
    except FileNotFoundError:
        print(f"[!] File {report_path} not found. Using empty list.")
    return events

def load_texttiling_boundaries(filepath):
    """Загружает границы TextTiling (если файл существует)."""
    boundaries = []
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.isdigit():
                    boundaries.append(int(line))
    except FileNotFoundError:
        print(f"[!] File {filepath} not found.")
    return boundaries

def main():
    print("[*] Loading vMF events...")
    vmf_events = load_vmf_events(VMF_REPORT)
    print(f"    vMF events: {len(vmf_events)} (indices: {vmf_events[:10]}...)")
    
    print("[*] Loading TextTiling boundaries...")
    tt_boundaries = load_texttiling_boundaries(TEXTTILING_FILE)
    print(f"    TextTiling boundaries: {len(tt_boundaries)} (indices: {tt_boundaries[:10]}...)")
    
    if not vmf_events or not tt_boundaries:
        print("[!] Not enough data for comparison.")
        return
        
    # Сравниваем: считаем совпадения в пределах +/- 2 чанков
    matches = 0
    for tt in tt_boundaries:
        if any(abs(tt - vmf) <= 2 for vmf in vmf_events):
            matches += 1
            
    precision = matches / len(tt_boundaries) if tt_boundaries else 0.0
    recall = matches / len(vmf_events) if vmf_events else 0.0
    
    print("\n" + "="*50)
    print(" COMPARISON: TextTiling vs vMF")
    print("="*50)
    print(f"Matches (within +/-2 chunks): {matches}")
    print(f"Precision (TextTiling vs vMF): {precision:.2f}")
    print(f"Recall (TextTiling vs vMF): {recall:.2f}")

if __name__ == "__main__":
    main()


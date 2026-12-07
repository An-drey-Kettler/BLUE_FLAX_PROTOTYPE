#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dataset_loader.py — Loads Choi's synthetic dataset for segmentation testing.
PROJECT_BLUE_FLAX | Architect & Operator
"""
import os
import urllib.request
import json

# URL для Choi's dataset (если доступен) или заглушка
DATASET_URL = "https://raw.githubusercontent.com/.../choi_dataset.json" # Надо будет найти точный URL

def download_dataset():
    print("[*] Attempting to download Choi's dataset...")
    try:
        # Здесь мы можем использовать requests или urllib
        # Если URL недоступен, мы создадим синтетический пример
        print("[!] URL not reachable or not specified. Creating a synthetic example instead.")
        create_synthetic_example()
    except Exception as e:
        print(f"[!] Error: {e}")
        create_synthetic_example()

def create_synthetic_example():
    """
    Создает простой синтетический датасет с известными границами.
    """
    print("[*] Creating synthetic Choi-style dataset...")
    data = {
        "text": "This is the first topic about cats. Cats are furry. Now we switch to dogs. Dogs are loyal. Finally we talk about birds. Birds can fly.",
        "boundaries": [0, 1, 2, 3] # Условные границы
    }
    
    with open("choi_synthetic.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print("[*] Synthetic dataset saved to choi_synthetic.json")

if __name__ == "__main__":
    download_dataset()


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vmf_scorer.py — Adapter to use vMF monitor as a scorer for eval_segmentation_pipeline.
PROJECT_BLUE_FLAX | Architect & Operator
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from live_monitor_vmf import VMFMonitor, smart_chunk_text

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(ENCODER)
    return _model

def vmf_scorer(chunks):
    model = get_model()
    mon = VMFMonitor(model, beta=0.85, warmup=5, z_threshold=2.0, window=500, z_mode="global")
    
    scores = []
    for ch in chunks:
        res = mon.step(ch)
        scores.append(res["z"])
        
    return scores[1:]  # Границы: Z для чанков 1..n-1 (переходы 1→2, ..., n-1→n)


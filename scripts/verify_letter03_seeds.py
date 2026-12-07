#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_letter03_seeds.py — Stability check across RNG seeds + per-event Z.
PROJECT_BLUE_FLAX | For Operator Andrey Kettler

Runs permutation test for seeds [42, 1, 7] and prints per-event Z-scores.
"""

import re
import numpy as np
from sentence_transformers import SentenceTransformer

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
MAX_CHARS, MIN_CHARS = 350, 60
N_PERM = 200
BETA = 0.85
Z_THRESHOLD = 2.0
WARMUP = 5
SEEDS = [42, 1, 7]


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


def mean_attractor_drift(embeddings, beta=BETA):
    n, d = embeddings.shape
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = embeddings / norms
    running = X[0].copy()
    drifts = []
    for i in range(1, n):
        mu = running / (np.linalg.norm(running) + 1e-12)
        drifts.append(1.0 - float(np.dot(mu, X[i])))
        running = beta * running + (1.0 - beta) * X[i]
    return float(np.mean(drifts)) if drifts else 0.0


def kappa_safe(R, d=384):
    R = float(np.clip(R, 1e-4, 0.9999))
    denom = max(1.0 - R * R, 1e-6)
    return float(min((R * (d - R * R)) / denom, 1e6))


def vmf_pwpe(embeddings, beta=BETA):
    n, d = embeddings.shape
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = embeddings / norms
    raw_drift = np.zeros(n)
    kappa = np.zeros(n)
    pwpe = np.zeros(n)
    running = X[0].copy()
    R = np.linalg.norm(running)
    kappa[0] = kappa_safe(R, d)
    for i in range(1, n):
        mu = running / (np.linalg.norm(running) + 1e-12)
        drift = 1.0 - float(np.dot(mu, X[i]))
        raw_drift[i] = drift
        pwpe[i] = kappa[i - 1] * drift
        running = beta * running + (1.0 - beta) * X[i]
        R = np.linalg.norm(running)
        kappa[i] = kappa_safe(R, d)
    return raw_drift, kappa, pwpe


def main():
    print("[*] Loading encoder:", ENCODER)
    model = SentenceTransformer(ENCODER)

    with open("test_text.txt", "r", encoding="utf-8") as f:
        text = f.read()
    chunks = smart_chunk_text(text)
    print(f"[*] Chunks: {len(chunks)}")

    print("[*] Encoding chunks...")
    emb = model.encode(chunks, show_progress_bar=False)

    actual = mean_attractor_drift(emb)
    print(f"\n[*] Actual mean attractor drift: {actual:.4f}")

    # ---- Permutation test across seeds ----
    print("\n===== PERMUTATION TEST ACROSS SEEDS =====")
    print(f"{'seed':>6} | {'perm_mean':>10} | {'perm_std':>9} | {'n_le':>5} | {'p_emp':>7}")
    print("-" * 55)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = np.array([mean_attractor_drift(emb[rng.permutation(len(chunks))])
                         for _ in range(N_PERM)])
        n_le = int(np.sum(perm <= actual))
        p_emp = n_le / N_PERM
        print(f"{seed:>6} | {perm.mean():>10.4f} | {perm.std():>9.4f} | {n_le:>5} | {p_emp:>7.4f}")

    # ---- Per-event Z ----
    raw_drift, kappa, pwpe = vmf_pwpe(emb)
    mean_p = np.mean(pwpe[WARMUP:])
    std_p = np.std(pwpe[WARMUP:]) + 1e-8
    z = (pwpe - mean_p) / std_p
    events = [i for i in range(WARMUP, len(chunks)) if z[i] >= Z_THRESHOLD]

    print("\n===== PER-EVENT Z-SCORES =====")
    print(f"{'idx':>5} | {'Z':>7} | {'drift':>7} | {'kappa':>8} | {'flag':<16}")
    print("-" * 55)
    for i in events:
        flag = "WARMUP_ARTIFACT" if i < WARMUP + 2 else ""
        print(f"{i:>5} | {z[i]:>7.2f} | {raw_drift[i]:>7.4f} | {kappa[i]:>8.2f} | {flag:<16}")

    stable = [i for i in events if i >= WARMUP + 2]
    print(f"\n[*] Total events Z>=2.0 : {len(events)}")
    print(f"[*] Stable events (skip warmup+2): {len(stable)}")
    print(f"[*] Max Z overall: {z[events].max():.2f} at idx {events[int(np.argmax(z[events]))]}")


if __name__ == "__main__":
    main()


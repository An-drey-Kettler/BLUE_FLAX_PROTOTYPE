#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_letter03.py — Independent re-check of claims in letter #03 to Daniel.
PROJECT_BLUE_FLAX | For Operator Andrey Kettler

Claims to verify:
  CLAIM A (permutation test): mean attractor drift (actual) = 0.4069;
     200 random permutations mean = 0.5016; empirical p < 0.005 (0/200).
  CLAIM B (vMF events): 14 distinct structural transitions at Z >= 2.0.

Run:  python verify_letter03.py
Requires: test_text.txt (UTF-8) in the same directory.
"""

import re
import numpy as np
from sentence_transformers import SentenceTransformer

# ----- CONFIG (must match what was reported in letter #03) ------------------
ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
MAX_CHARS = 350
MIN_CHARS = 60
N_PERM = 200
BETA = 0.85
Z_THRESHOLD = 2.0
WARMUP = 5


# ----- Chunking (identical logic to vector_stabilizer_v3/v4) -----------------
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


# ----- Attractor drift (same as v3: mean drift from running center) ----------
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


# ----- Banerjee kappa (safe) -------------------------------------------------
def kappa_safe(R, d=384):
    R = float(np.clip(R, 1e-4, 0.9999))
    denom = max(1.0 - R * R, 1e-6)
    return float(min((R * (d - R * R)) / denom, 1e6))


# ----- vMF PWPE (same as vector_stabilizer_v4_vmf.py) -----------------------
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
    print(f"[*] Chunks: {len(chunks)} (max_chars={MAX_CHARS}, min_chars={MIN_CHARS})")

    print("[*] Encoding chunks...")
    emb = model.encode(chunks, show_progress_bar=False)

    # ---------- CLAIM A: permutation test ----------
    actual = mean_attractor_drift(emb)
    rng = np.random.default_rng(42)
    perm_means = []
    for k in range(N_PERM):
        idx = rng.permutation(len(chunks))
        perm_means.append(mean_attractor_drift(emb[idx]))
    perm_means = np.array(perm_means)
    # empirical p: fraction of permutations with mean drift <= actual
    p_emp = float(np.mean(perm_means <= actual))

    print("\n===== CLAIM A: PERMUTATION TEST =====")
    print(f"  Actual mean attractor drift : {actual:.4f}   (claimed 0.4069)")
    print(f"  Permutations                : {N_PERM}")
    print(f"  Perm mean drift             : {perm_means.mean():.4f}   (claimed 0.5016)")
    print(f"  Perm std                    : {perm_means.std():.4f}")
    print(f"  Empirical p (<= actual)     : {p_emp:.4f}   (claimed < 0.005)")
    n_le = int(np.sum(perm_means <= actual))
    print(f"  Permutations <= actual      : {n_le}/{N_PERM}   (claimed 0/200)")

    # ---------- CLAIM B: vMF events at Z >= 2.0 ----------
    raw_drift, kappa, pwpe = vmf_pwpe(emb)
    mean_p = np.mean(pwpe[WARMUP:])
    std_p = np.std(pwpe[WARMUP:]) + 1e-8
    z = (pwpe - mean_p) / std_p
    events = [i for i in range(WARMUP, len(chunks)) if z[i] >= Z_THRESHOLD]

    print("\n===== CLAIM B: vMF EVENTS (Z >= 2.0) =====")
    print(f"  Total chunks                : {len(chunks)}")
    print(f"  Warmup                      : {WARMUP}")
    print(f"  Mean PWPE (post-warmup)     : {mean_p:.4f}")
    print(f"  Std  PWPE (post-warmup)     : {std_p:.4f}")
    print(f"  Events at Z >= {Z_THRESHOLD}       : {len(events)}   (claimed 14)")
    if events:
        print(f"  Event indices               : {events}")
        print(f"  Max Z                       : {z[events].max():.2f}   (claimed 4.32)")

    print("\n===== SUMMARY =====")
    print(f"  Claim A drift 0.4069 : {'CONFIRMED' if abs(actual-0.4069) < 0.01 else 'MISMATCH'}")
    print(f"  Claim A perm 0.5016  : {'CONFIRMED' if abs(perm_means.mean()-0.5016) < 0.01 else 'MISMATCH'}")
    print(f"  Claim A p < 0.005    : {'CONFIRMED' if p_emp < 0.005 else 'MISMATCH'}")
    print(f"  Claim B 14 events    : {'CONFIRMED' if len(events)==14 else f'MISMATCH (got {len(events)})'}")
    print(f"  Claim B max Z 4.32   : {'CONFIRMED' if events and abs(z[events].max()-4.32) < 0.1 else 'MISMATCH'}")


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audit_b14_item20.py — Item 20: same-language donors + held-out document."""
import hashlib
import subprocess
import time
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sentence_transformers import SentenceTransformer
from live_monitor_vmf import VMFMonitor, smart_chunk_text

HELD_OUT_FILE = "raw_1.txt"
WARMUP = 5
Z_THRESHOLD = 2.0
INJECTION_SITES = None  # will be randomized below

DONORS_RU = [
    "Чёрные дыры обладают настолько сильным гравитационным притяжением, что даже свет не может покинуть их горизонт событий.",
    "Для приготовления борща нужен наваристый бульон, свежая свёкла, капуста, картофель и щепотка кислинки в конце.",
    "Марафонская дистанция составляет сорок два километра сто девяносто пять метров, и бегуны преодолевают её за несколько часов.",
    "В тысяча четыреста девяносто втором году Христофор Колумб достиг берегов Америки, открыв новую эпоху для Европы.",
]


def get_meta() -> str:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = "n/a (workspace not under git)"
    file_sha = hashlib.sha256(open(HELD_OUT_FILE, "rb").read()).hexdigest()[:16]
    return (
        f"Git commit: {commit} | sentence-transformers: {__import__('sentence_transformers').__version__} | "
        f"{HELD_OUT_FILE} SHA256[:16]: {file_sha} | "
        f"upstream: github.com/An-drey-Kettler/BLUE_FLAX_PROTOTYPE"
    )


class CachedEncoder:
    def __init__(self, emb_map):
        self.emb_map = emb_map
    def get_embedding_dimension(self):
        return 384
    def encode(self, texts, **kwargs):
        return np.array([self.emb_map[t] for t in texts])


def run_splice_test(cached_model, chunks, donor_text, insert_pos):
    if insert_pos >= len(chunks):
        return None, None, None
    spliced = chunks[:insert_pos] + [donor_text] + chunks[insert_pos:]
    mon = VMFMonitor(
        cached_model,
        beta=0.85,
        warmup=WARMUP,
        z_threshold=Z_THRESHOLD,
        window=500,
        z_mode="global",
    )
    z_scores = []
    for i, ch in enumerate(spliced):
        res = mon.step(ch)
        z_scores.append(float(res["z"]))
    return z_scores, insert_pos, donor_text


def main():
    print(f"[*] Reading {HELD_OUT_FILE}...")
    with open(HELD_OUT_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = smart_chunk_text(text)
    print(f"[*] Total chunks: {len(chunks)}")
    if len(chunks) < 100:
        print("[!] Too few chunks for splices.")
        return

    print("[*] Loading model and precomputing embeddings once...")
    raw_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    unique_texts = list(set(chunks + DONORS_RU))
    vectors = raw_model.encode(unique_texts, show_progress_bar=True)
    cached_model = CachedEncoder(dict(zip(unique_texts, vectors)))

    # Randomized splice sites (Item 18 style) within [60, len-60]
    rng_sites = np.random.default_rng(42)
    n_sites = 17
    lo, hi = 60, max(61, len(chunks) - 60)
    sites = sorted(rng_sites.choice(np.arange(lo, hi), size=min(n_sites, hi - lo), replace=False).tolist())
    print(f"[*] Randomized sites (seed=42, n={len(sites)}): {sites}")

    y_true, y_scores = [], []
    entry_zs, recovery_zs, false_alarm_zs = [], [], []
    donor_results = {}

    for donor in DONORS_RU:
        donor_tag = donor[:20]
        d_y_true, d_y_scores = [], []
        for pos in sites:
            z_scores, true_pos, _ = run_splice_test(cached_model, chunks, donor, pos)
            if z_scores is None:
                continue
            d_y_true.append(1)
            d_y_scores.append(z_scores[true_pos])
            entry_zs.append(z_scores[true_pos])
            recovery_zs.append(z_scores[true_pos + 1] if true_pos + 1 < len(z_scores) else 0.0)
            for i, zv in enumerate(z_scores):
                if abs(i - true_pos) > 2:
                    d_y_true.append(0)
                    d_y_scores.append(zv)
                    false_alarm_zs.append(zv)
        donor_results[donor_tag] = (d_y_true, d_y_scores)
        y_true.extend(d_y_true)
        y_scores.extend(d_y_scores)

    auroc = roc_auc_score(y_true, y_scores)
    auprc = average_precision_score(y_true, y_scores)
    print(f"\n[*] AUROC (all donors, held-out={HELD_OUT_FILE}): {auroc:.4f}")
    print(f"[*] AUPRC: {auprc:.4f}")
    print(f"[*] Total samples: {len(y_true)} | Positives: {sum(y_true)}")

    print(f"[*] Entry Z mean: {np.mean(entry_zs):.4f} | p50: {np.percentile(entry_zs, 50):.4f}")
    print(f"[*] Recovery Z mean: {np.mean(recovery_zs):.4f} | p50: {np.percentile(recovery_zs, 50):.4f}")
    print(f"[*] False alarms (Z >= {Z_THRESHOLD}): {sum(1 for z in false_alarm_zs if z >= Z_THRESHOLD)} / {len(false_alarm_zs)}")

    print("\n[*] Per-donor AUROC:")
    for tag, (dy, ds) in donor_results.items():
        if len(set(dy)) > 1:
            print(f"    {tag}: {roc_auc_score(dy, ds):.4f}")


if __name__ == "__main__":
    main()


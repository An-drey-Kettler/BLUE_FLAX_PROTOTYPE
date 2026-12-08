#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import re
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from live_monitor_vmf import smart_chunk_text


def pk_metric(ref: np.ndarray, hyp: np.ndarray, k: int) -> float:
    n = len(ref)
    if n <= k:
        return 0.0
    ref_seg = np.cumsum(ref)
    hyp_seg = np.cumsum(hyp)
    err = sum(int((ref_seg[i] == ref_seg[i + k]) != (hyp_seg[i] == hyp_seg[i + k])) for i in range(n - k))
    return err / float(n - k)


def windowdiff_metric(ref: np.ndarray, hyp: np.ndarray, k: int) -> float:
    n = len(ref)
    if n <= k:
        return 0.0
    err = sum(int(np.sum(ref[i + 1 : i + k + 1]) != np.sum(hyp[i + 1 : i + k + 1])) for i in range(n - k))
    return err / float(n - k)


def texttiling_boundaries(chunks: list, w: int = 3) -> np.ndarray:
    n = len(chunks)
    toks = [set(re.findall(r"[a-z0-9]{3,}", c.lower())) for c in chunks]
    gaps = np.zeros(n)
    for i in range(w, n - w):
        left = set().union(*toks[i - w : i])
        right = set().union(*toks[i : i + w])
        denom = max(1.0, np.sqrt(len(left) * len(right)))
        gaps[i] = len(left & right) / denom
    depths = np.zeros(n)
    for i in range(w, n - w):
        l_max = np.max(gaps[max(0, i - w) : i + 1])
        r_max = np.max(gaps[i : min(n, i + w + 1)])
        depths[i] = max(0.0, 0.5 * ((l_max - gaps[i]) + (r_max - gaps[i])))
    valid = depths[depths > 0]
    thresh = (np.mean(valid) + 0.8 * np.std(valid)) if len(valid) else 1.0
    return (depths >= thresh).astype(int)


def vmf_boundaries(vecs: np.ndarray, beta: float = 0.85, warmup: int = 50, z_thresh: float = 2.0) -> np.ndarray:
    n, dim = vecs.shape
    pwpe = np.zeros(n)
    mu = vecs[0].astype(np.float64).copy()
    for t in range(1, n):
        v = vecs[t].astype(np.float64)
        mu_norm = float(np.linalg.norm(mu))
        d = max(0.0, 1.0 - float(np.dot(v, mu / max(1e-12, mu_norm))))
        r = float(np.clip(mu_norm, 1e-6, 1.0 - 1e-6))
        k = min((r * (dim - r * r)) / max(1e-6, 1.0 - r * r), 800.0)
        pwpe[t] = k * d
        mu = beta * mu + (1.0 - beta) * v
    alerts = np.zeros(n, dtype=int)
    for t in range(warmup, n):
        past = pwpe[5:t]
        if len(past) >= 10 and (pwpe[t] - np.mean(past)) / max(1e-6, np.std(past)) >= z_thresh:
            alerts[t] = 1
    return alerts


def main():
    t0 = time.perf_counter()
    with open("wikisection_en_city_train.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cpu", local_files_only=True)
    rng = np.random.default_rng(42)

    long_arts = []
    for art in [a for a in data if len(a.get("text", "")) > 32000][:12]:
        txt = art.get("text", "")
        chunks = smart_chunk_text(txt)
        if len(chunks) > 100:
            long_arts.append((art, chunks))

    pk_rnd, wd_rnd, pk_tt, wd_tt, pk_vmf, wd_vmf = [], [], [], [], [], []
    for art, chunks in long_arts[:15]:
        txt = art["text"]
        sec_starts = {ann["begin"] for ann in art.get("annotations", []) if ann.get("begin", 0) > 0}
        ref = np.zeros(len(chunks), dtype=int)
        pos = 0
        for i, ch in enumerate(chunks):
            idx = txt.find(ch[:40], pos)
            if idx != -1:
                if any(pos <= b <= idx + len(ch) for b in sec_starts):
                    ref[i] = 1
                pos = idx + len(ch)

        ref_eval = ref[50:]
        if np.sum(ref_eval) == 0:
            continue
        k = max(2, int(round(len(ref_eval) / (2.0 * np.sum(ref_eval)))))
        vecs = np.asarray(model.encode(chunks, normalize_embeddings=True, show_progress_bar=False))
        hyp_vmf = vmf_boundaries(vecs)[50:]
        hyp_tt = texttiling_boundaries(chunks)[50:]
        hyp_rnd = (rng.random(len(ref_eval)) < np.mean(hyp_vmf)).astype(int)

        pk_rnd.append(pk_metric(ref_eval, hyp_rnd, k))
        wd_rnd.append(windowdiff_metric(ref_eval, hyp_rnd, k))
        pk_tt.append(pk_metric(ref_eval, hyp_tt, k))
        wd_tt.append(windowdiff_metric(ref_eval, hyp_tt, k))
        pk_vmf.append(pk_metric(ref_eval, hyp_vmf, k))
        wd_vmf.append(windowdiff_metric(ref_eval, hyp_vmf, k))

    report = "\n".join([
        "=" * 80,
        f"PROJECT_BLUE_FLAX — Item B9 & B10 Audit: WikiSection Pk / WindowDiff (N={len(pk_vmf)} long articles >100 chunks, post-warmup)",
        "=" * 80,
        f"{'Method':<28} | {'Pk (lower=better)':<20} | {'WindowDiff (lower=better)'}",
        "-" * 80,
        f"{'Random Chance Baseline':<28} | {np.mean(pk_rnd):.4f} +/- {np.std(pk_rnd):.4f}   | {np.mean(wd_rnd):.4f} +/- {np.std(wd_rnd):.4f}",
        f"{'TextTiling (Depth Score)':<28} | {np.mean(pk_tt):.4f} +/- {np.std(pk_tt):.4f}   | {np.mean(wd_tt):.4f} +/- {np.std(wd_tt):.4f}",
        f"{'Adaptive vMF (PWPE Z>=2)':<28} | {np.mean(pk_vmf):.4f} +/- {np.std(pk_vmf):.4f}   | {np.mean(wd_vmf):.4f} +/- {np.std(wd_vmf):.4f}",
        "=" * 80,
        f"Runtime: {time.perf_counter() - t0:.2f}s",
    ])
    print(report)
    with open("PHASE_EVENTS/BENCHMARKS/wikisection_pk_windowdiff_report.txt", "w", encoding="utf-8") as out:
        out.write(report + "\n")


if __name__ == "__main__":
    main()

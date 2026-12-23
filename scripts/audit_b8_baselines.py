#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/audit_b8_baselines.py — Response to Daniel Friedman Review Item B8 & B13.
Evaluates Adaptive vMF (PWPE) vs. 3 honest baselines (Adjacent Cosine, Raw EMA Centroid,
and CUSUM) across the exact 17 splice sites on test_text.txt, with 1,000-resample
bootstrap 95% CI over injection sites, Precision@K, and Recall@1%FPR.
"""
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from live_monitor_vmf import smart_chunk_text

DONOR_TEXT = (
    "This is a completely out-of-context sentence about quantum physics "
    "and black holes. It has nothing to do with the current dialogue."
)
INJECTION_SITES = None  # randomized sites (seed 42) below


def banerjee_kappa(r_bar: float, dim: int = 384, cap: float = 1.0e6) -> float:
    r = float(np.clip(r_bar, 1e-6, 1.0 - 1e-6))
    return float(min((r * (dim - r * r)) / max(1e-6, 1.0 - r * r), cap))


def causal_z(series: np.ndarray, warmup: int = 5) -> np.ndarray:
    """Prior-only Z-score, matching VMFMonitor: history starts after warmup,
    appended AFTER computing Z (prior-only), with zero-variance guard."""
    z = np.zeros_like(series, dtype=np.float64)
    hist = []
    for t in range(warmup, len(series)):
        if len(hist) >= 3:
            arr = np.asarray(hist, dtype=np.float64)
            m = float(arr.mean())
            s_raw = float(arr.std())
            z[t] = 0.0 if s_raw < 1e-6 else (float(series[t]) - m) / s_raw
        hist.append(float(series[t]))
    return z


def score_sequence(vecs: np.ndarray, beta: float = 0.85) -> dict:
    n, dim = vecs.shape
    adj_dist = np.zeros(n)
    raw_drift = np.zeros(n)
    pwpe = np.zeros(n)

    mu = vecs[0].astype(np.float64).copy()
    for t in range(1, n):
        v = vecs[t].astype(np.float64)
        adj_dist[t] = max(0.0, 1.0 - float(np.dot(v, vecs[t - 1])))
        mu_norm = float(np.linalg.norm(mu))
        mu_unit = mu / max(1e-12, mu_norm)
        d = max(0.0, 1.0 - float(np.dot(v, mu_unit)))
        k = banerjee_kappa(min(1.0, mu_norm), dim)
        raw_drift[t] = d
        pwpe[t] = k * d
        mu = beta * mu + (1.0 - beta) * v

    z_raw = causal_z(raw_drift)
    cusum = np.zeros(n)
    s_pos = 0.0
    for t in range(1, n):
        s_pos = max(0.0, s_pos + z_raw[t] - 0.5)
        cusum[t] = s_pos

    return {
        "Adjacent Cosine (Z)": causal_z(adj_dist),
        "Raw EMA Centroid (Z)": z_raw,
        "CUSUM (Drift)": cusum,
        "Adaptive vMF PWPE (Z)": causal_z(pwpe),
    }

def auprc_grouped(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average precision with ties grouped over unique score thresholds."""
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    unique_scores, idx_start = np.unique(s_sorted, return_index=True)
    unique_scores = unique_scores[::-1]
    idx_start = idx_start[::-1]

    cum_tp = np.cumsum(y_sorted)
    total_pos = int(np.sum(y_true == 1))
    if total_pos == 0:
        return 0.0
    group_ends = list(idx_start[1:]) + [len(y_sorted)]
    ap = 0.0
    prev_recall = 0.0
    for start, end in zip(idx_start, group_ends):
        tp_at = int(cum_tp[end - 1])
        n_at = end
        precision = tp_at / n_at if n_at > 0 else 0.0
        recall = tp_at / total_pos
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return float(ap)


def metrics_from_sites(site_scores: dict) -> dict:
    pos = np.array([site_scores[s][0] for s in INJECTION_SITES])
    neg = np.concatenate([site_scores[s][1] for s in INJECTION_SITES])

    # AUROC with ties counted as 0.5 (unchanged; correct)
    wins = sum(np.sum(p > neg) + 0.5 * np.sum(p == neg) for p in pos)
    auroc = wins / (len(pos) * len(neg))

    y_true = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    y_score = np.concatenate([pos, neg])

    # --- AUPRC with ties grouped ---
    auprc = auprc_grouped(y_true, y_score)

    # --- P@17 with explicit worst-case tie policy ---
    top17_scores = np.sort(y_score)[::-1][:17]
    cutoff = top17_scores[-1]
    strictly_above = np.sum(pos > cutoff)
    p_at_17_worst = float(strictly_above / 17.0)

    # --- Recall at achieved FPR <= 1% with explicit threshold ---
    neg_sorted = np.sort(neg)[::-1]
    n_neg = len(neg)
    k_allowed = int(np.floor(0.01 * n_neg))
    if k_allowed >= n_neg:
        thresh = -np.inf
    else:
        thresh = neg_sorted[k_allowed]
    rec_1pct = float(np.mean(pos > thresh)) if np.isfinite(thresh) else 1.0
    achieved_fpr = float(np.mean(neg > thresh)) if np.isfinite(thresh) else 0.0

    return {
        "auroc": auroc,
        "auprc": auprc,
        "p17": p_at_17_worst,
        "r1fpr": rec_1pct,
        "achieved_fpr_at_r1fpr": achieved_fpr,
    }


def bootstrap_ci(site_scores: dict, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    aurocs, auprcs = [], []
    for _ in range(n_boot):
        sampled = rng.choice(INJECTION_SITES, size=len(INJECTION_SITES), replace=True)
        pos = np.array([site_scores[s][0] for s in sampled])
        neg = np.concatenate([site_scores[s][1] for s in sampled])
        wins = sum(np.sum(p > neg) + 0.5 * np.sum(p == neg) for p in pos)
        aurocs.append(wins / (len(pos) * len(neg)))

        y_true = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        y_score = np.concatenate([pos, neg])
        auprcs.append(auprc_grouped(y_true, y_score))
    return (
        (float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))),
        (float(np.percentile(auprcs, 2.5)), float(np.percentile(auprcs, 97.5))),
    )


def main():
    t0 = time.perf_counter()
    with open("test_text.txt", "r", encoding="utf-8") as f:
        raw = f.read()
    chunks = smart_chunk_text(raw)
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cpu", local_files_only=True)
    base_vecs = np.asarray(model.encode(chunks, normalize_embeddings=True, show_progress_bar=False))
    donor_vec = np.asarray(model.encode([DONOR_TEXT], normalize_embeddings=True, show_progress_bar=False))

    # Randomized splice sites (Item 18 style): 17 sites in [60, 300), seed 42
    global INJECTION_SITES
    rng_sites = np.random.default_rng(42)
    INJECTION_SITES = sorted(rng_sites.choice(np.arange(60, 300), size=17, replace=False).tolist())

    methods = ["Adjacent Cosine (Z)", "Raw EMA Centroid (Z)", "CUSUM (Drift)", "Adaptive vMF PWPE (Z)"]
    all_site_scores = {m: {} for m in methods}

    for pos in INJECTION_SITES:
        vecs = np.vstack([base_vecs[:pos], donor_vec, base_vecs[pos:]])
        res = score_sequence(vecs, beta=0.85)
        n = len(vecs)
        keep = [i for i in range(5, n) if abs(i - pos) > 2]
        for m in methods:
            sc = res[m]
            pos_sc = float(sc[pos])
            neg_sc = sc[keep]
            all_site_scores[m][pos] = (pos_sc, neg_sc)

    dt = time.perf_counter() - t0
    lines = [
        "=" * 88,
        "PROJECT_BLUE_FLAX — Item B8 & B13 Audit: Baselines & 1,000-Bootstrap 95% CI",
        f"Corpus: test_text.txt ({len(chunks)} chunks) | Sites: {len(INJECTION_SITES)} | Runtime: {dt:.2f}s",
        "=" * 88,
        f"{'Method':<24} | {'AUROC (95% CI)':<22} | {'AUPRC (95% CI)':<21} | {'P@17':<6} | {'R@1%FPR'}",
        "-" * 88,
    ]
    for m in methods:
        met = metrics_from_sites(all_site_scores[m])
        ci_auc, ci_prc = bootstrap_ci(all_site_scores[m])
        lines.append(
            f"{m:<24} | {met['auroc']:.4f} [{ci_auc[0]:.3f},{ci_auc[1]:.3f}] | "
            f"{met['auprc']:.4f} [{ci_prc[0]:.3f},{ci_prc[1]:.3f}] | "
            f"{met['p17']*100:5.1f}% | {met['r1fpr']*100:6.1f}%"
        )
    lines.append("=" * 88)
    out_txt = "\n".join(lines)
    print(out_txt)
    with open("PHASE_EVENTS/BENCHMARKS/b8_bootstrap_baselines_report.txt", "w", encoding="utf-8") as out:
        out.write(out_txt + "\n")


if __name__ == "__main__":
    main()

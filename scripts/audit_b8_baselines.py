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
    "A black hole is a region of spacetime where gravity is so strong that nothing, "
    "not even light or other electromagnetic waves, has enough energy to escape its event horizon."
)
INJECTION_SITES = list(range(60, 301, 15))


def banerjee_kappa(r_bar: float, dim: int = 384, cap: float = 800.0) -> float:
    r = float(np.clip(r_bar, 1e-6, 1.0 - 1e-6))
    return float(min((r * (dim - r * r)) / max(1e-6, 1.0 - r * r), cap))


def causal_z(series: np.ndarray, warmup: int = 5) -> np.ndarray:
    z = np.zeros_like(series, dtype=np.float64)
    for t in range(warmup, len(series)):
        past = series[:t]
        z[t] = (series[t] - np.mean(past)) / max(1e-6, np.std(past))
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


def metrics_from_sites(site_scores: dict) -> dict:
    pos = np.array([site_scores[s][0] for s in INJECTION_SITES])
    neg = np.concatenate([site_scores[s][1] for s in INJECTION_SITES])

    wins = sum(np.sum(p > neg) + 0.5 * np.sum(p == neg) for p in pos)
    auroc = wins / (len(pos) * len(neg))

    y_true = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    y_score = np.concatenate([pos, neg])
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    auprc = float(np.sum(prec[y_sorted == 1]) / len(pos))

    p_at_17 = float(np.mean(y_sorted[:17]))
    thresh_1pct = float(np.quantile(neg, 0.99))
    rec_1pct = float(np.mean(pos >= thresh_1pct))

    return {"auroc": auroc, "auprc": auprc, "p17": p_at_17, "r1fpr": rec_1pct}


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
        order = np.argsort(-y_score)
        y_sorted = y_true[order]
        tp = np.cumsum(y_sorted)
        prec = tp / np.arange(1, len(y_sorted) + 1)
        auprcs.append(float(np.sum(prec[y_sorted == 1]) / len(pos)))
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

    methods = ["Adjacent Cosine (Z)", "Raw EMA Centroid (Z)", "CUSUM (Drift)", "Adaptive vMF PWPE (Z)"]
    all_site_scores = {m: {} for m in methods}

    for pos in INJECTION_SITES:
        vecs = np.vstack([base_vecs[:pos], donor_vec, base_vecs[pos:]])
        res = score_sequence(vecs, beta=0.85)
        n = len(vecs)
        keep = [i for i in range(5, n) if abs(i - pos) > 2]
        for m in methods:
            sc = res[m]
            pos_sc = float(max(sc[pos], sc[min(n - 1, pos + 1)]))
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

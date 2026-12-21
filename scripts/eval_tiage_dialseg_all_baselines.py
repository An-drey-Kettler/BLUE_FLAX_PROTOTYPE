#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import glob
import hashlib
import json
import time
import numpy as np
from scipy.special import gammaln
from sklearn.metrics import roc_auc_score, f1_score
from sentence_transformers import SentenceTransformer

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
BETA = 0.85
SEED = 20261212

def kappa_banerjee(r, d=384):
    r = float(np.clip(r, 1e-4, 0.9999))
    return float(min((r * (d - r * r)) / max(1.0 - r * r, 1e-6), 1e6))

def prior_only_z(scores, warmup):
    z = np.full(len(scores), -1e9, dtype=np.float64)
    for i in range(warmup, len(scores)):
        hist = scores[1:i]
        if len(hist) >= 2:
            z[i] = (scores[i] - np.mean(hist)) / (np.std(hist) + 1e-8)
    return z

def prior_only_cusum(dists, warmup=3, slack=0.5):
    """Strict causal Page's CUSUM on adjacent cosine distances."""
    n = len(dists)
    scores = np.full(n, -1e9, dtype=np.float64)
    s_pos = 0.0
    for i in range(warmup, n):
        hist = dists[1:i]
        mu0 = float(np.mean(hist))
        sd0 = float(np.std(hist)) + 1e-8
        z_t = (dists[i] - mu0) / sd0
        s_pos = max(0.0, s_pos + z_t - slack)
        scores[i] = s_pos
    return scores

def bocpd_student_t(dists, warmup=3, hazard=1.0 / 15.0):
    """Exact Bayesian Online Change Point Detection (Adams & MacKay, 2007) with NIG/Student-t."""
    n = len(dists)
    cp_prob = np.full(n, -1e9, dtype=np.float64)
    if n <= warmup:
        return cp_prob

    # Weakly informative Normal-Inverse-Gamma prior calibrated on initial distances
    mu0 = float(np.mean(dists[1:warmup])) if warmup > 1 else 0.5
    kappa0 = 1.0
    alpha0 = 1.0
    beta0 = 0.05

    R = np.array([1.0], dtype=np.float64)
    mus = np.array([mu0], dtype=np.float64)
    kappas = np.array([kappa0], dtype=np.float64)
    alphas = np.array([alpha0], dtype=np.float64)
    betas = np.array([beta0], dtype=np.float64)

    for t in range(1, n):
        x = float(dists[t])
        # Student-t predictive log-likelihood for each run length
        df = 2.0 * alphas
        scale2 = betas * (kappas + 1.0) / (alphas * kappas)
        log_pred = (
            gammaln((df + 1.0) / 2.0)
            - gammaln(df / 2.0)
            - 0.5 * np.log(df * np.pi * scale2)
            - ((df + 1.0) / 2.0) * np.log(1.0 + ((x - mus) ** 2) / (df * scale2))
        )
        pred_probs = np.exp(log_pred - np.max(log_pred))

        # Growth and changepoint probabilities
        growth_probs = R * pred_probs * (1.0 - hazard)
        cp_mass = float(np.sum(R * pred_probs * hazard))
        new_R = np.empty(len(R) + 1, dtype=np.float64)
        new_R[0] = cp_mass
        new_R[1:] = growth_probs
        norm = float(np.sum(new_R))
        if norm > 0.0:
            new_R /= norm
        else:
            new_R[0] = 1.0
            new_R[1:] = 0.0

        if t >= warmup:
            cp_prob[t] = float(new_R[0])

        # Conjugate NIG parameter update
        new_kappas = np.empty_like(new_R)
        new_mus = np.empty_like(new_R)
        new_alphas = np.empty_like(new_R)
        new_betas = np.empty_like(new_R)

        new_kappas[0] = kappa0
        new_mus[0] = mu0
        new_alphas[0] = alpha0
        new_betas[0] = beta0

        new_kappas[1:] = kappas + 1.0
        new_mus[1:] = (kappas * mus + x) / (kappas + 1.0)
        new_alphas[1:] = alphas + 0.5
        new_betas[1:] = betas + (kappas * ((x - mus) ** 2)) / (2.0 * (kappas + 1.0))

        R, mus, kappas, alphas, betas = new_R, new_mus, new_kappas, new_alphas, new_betas

    return cp_prob

def compute_scores(vecs, warmup=3):
    n, d = vecs.shape
    adj_dist = np.zeros(n)
    ema_drift = np.zeros(n)
    vmf_pwpe = np.zeros(n)

    running_vec = vecs[0].copy()
    mu = running_vec / (np.linalg.norm(running_vec) + 1e-12)
    kappa_prev = kappa_banerjee(np.linalg.norm(running_vec), d)

    for i in range(1, n):
        x = vecs[i]
        adj_dist[i] = 1.0 - float(np.dot(vecs[i - 1], x))
        drift = 1.0 - float(np.dot(mu, x))
        ema_drift[i] = drift
        vmf_pwpe[i] = kappa_prev * drift

        running_vec = BETA * running_vec + (1.0 - BETA) * x
        r = float(np.linalg.norm(running_vec))
        mu = running_vec / (r + 1e-12)
        kappa_prev = kappa_banerjee(r, d)

    return {
        "vMF_PWPE": prior_only_z(vmf_pwpe, warmup),
        "Raw_EMA": prior_only_z(ema_drift, warmup),
        "RollingZ_Cosine": prior_only_z(adj_dist, warmup),
        "CUSUM_Cosine": prior_only_cusum(adj_dist, warmup),
        "BOCPD_Cosine": bocpd_student_t(adj_dist, warmup),
    }

def pk_windowdiff(ref, hyp, k=None):
    n = len(ref)
    if k is None:
        num_segs = int(np.sum(ref)) + 1
        mean_seg = n / max(num_segs, 1)
        k = max(1, int(round(mean_seg / 2.0)))
    if n <= k:
        return 0.0, 0.0
    ref_seg = np.cumsum(ref)
    hyp_seg = np.cumsum(hyp)
    pk_err = sum(int((ref_seg[i] == ref_seg[i + k]) != (hyp_seg[i] == hyp_seg[i + k])) for i in range(n - k))
    wd_err = sum(int(np.sum(ref[i + 1:i + k + 1]) != np.sum(hyp[i + 1:i + k + 1])) for i in range(n - k))
    return pk_err / (n - k), wd_err / (n - k)

def load_dataset(pattern):
    dialogues = []
    manifest = {}
    for fp in sorted(glob.glob(pattern)):
        raw = open(fp, "rb").read()
        manifest[fp] = hashlib.sha256(raw).hexdigest()[:16]
        data = json.loads(raw.decode("utf-8"))
        for item in data:
            if isinstance(item, dict) and "utterances" in item and "segments" in item:
                utts = item["utterances"]
                segs = item["segments"]
                ref = np.zeros(len(utts), dtype=int)
                pos = 0
                for s_len in segs[:-1]:
                    pos += int(s_len)
                    if 0 < pos < len(utts):
                        ref[pos] = 1
                if len(utts) >= 6 and np.sum(ref) >= 1:
                    dialogues.append((utts, ref))
            elif isinstance(item, list) and len(item) >= 6:
                utts = [x[0] for x in item]
                ref = np.zeros(len(utts), dtype=int)
                for idx, x in enumerate(item):
                    if idx > 0 and str(x[1]).strip() == "1":
                        ref[idx] = 1
                if np.sum(ref) >= 1:
                    dialogues.append((utts, ref))
    return dialogues, manifest

def evaluate_corpus(name, dialogues, model, rng):
    t0 = time.time()
    all_utts = [u for utts, _ in dialogues for u in utts]
    print(f"[*] {name}: кодируем {len(all_utts)} реплик ({len(dialogues)} диалогов)...")
    all_vecs = np.asarray(model.encode(all_utts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)

    methods = ["vMF_PWPE", "Raw_EMA", "RollingZ_Cosine", "CUSUM_Cosine", "BOCPD_Cosine", "Random"]
    res = {m: {"pk": [], "wd": [], "f1": [], "y_true": [], "y_score": []} for m in methods}

    offset = 0
    for utts, ref in dialogues:
        n = len(utts)
        vecs = all_vecs[offset:offset + n]
        offset += n

        scores = compute_scores(vecs, warmup=3)
        valid_idx = list(range(3, n))
        budget = max(1, int(np.sum(ref[3:])))

        for m in methods:
            if m == "Random":
                z = np.full(n, -1e9)
                for idx in valid_idx:
                    z[idx] = rng.random()
            else:
                z = scores[m]

            top_idx = sorted(valid_idx, key=lambda i: z[i], reverse=True)[:budget]
            hyp = np.zeros(n, dtype=int)
            for idx in top_idx:
                hyp[idx] = 1

            pk, wd = pk_windowdiff(ref, hyp)
            res[m]["pk"].append(pk)
            res[m]["wd"].append(wd)
            res[m]["f1"].append(f1_score(ref[3:], hyp[3:], zero_division=0))
            res[m]["y_true"].extend(ref[3:].tolist())
            res[m]["y_score"].extend(z[3:].tolist())

    lines = [f"\n=== {name} (Turn-Level, Oracle-Matched Budget K, n={len(dialogues)} dialogues, {time.time()-t0:.1f}s) ==="]
    lines.append(f"{'Method':<18} | {'Pk (↓)':<10} | {'WD (↓)':<10} | {'F1 (↑)':<10} | {'AUROC (↑)':<10}")
    lines.append("-" * 68)
    for m in methods:
        pk_m = float(np.mean(res[m]["pk"]))
        wd_m = float(np.mean(res[m]["wd"]))
        f1_m = float(np.mean(res[m]["f1"]))
        auroc = roc_auc_score(res[m]["y_true"], res[m]["y_score"])
        lines.append(f"{m:<18} | {pk_m:<10.4f} | {wd_m:<10.4f} | {f1_m:<10.4f} | {auroc:<10.4f}")
    return "\n".join(lines)

def main():
    rng = np.random.default_rng(SEED)
    print(f"[*] Загружаем {ENCODER}...")
    model = SentenceTransformer(ENCODER)

    tiage_d, tiage_m = load_dataset("tiage_part_*.json")
    dialseg_d, dialseg_m = load_dataset("dialseg_part_*.json")

    report = [
        "=" * 68,
        "TIAGE & DIALSEG711 STRICT PRIOR-ONLY BENCHMARK (WITH CUSUM & BOCPD)",
        f"Encoder: {ENCODER} | Beta: {BETA} | Seed: {SEED}",
        f"TIAGE manifest: {json.dumps(tiage_m)}",
        f"DIALSEG manifest: {json.dumps(dialseg_m)}",
        "=" * 68,
    ]
    report.append(evaluate_corpus("TIAGE", tiage_d, model, rng))
    report.append(evaluate_corpus("DIALSEG711", dialseg_d, model, rng))

    full_text = "\n".join(report)
    print(full_text)
    with open("TIAGE_DIALSEG_ALL_BASELINES_REPORT.txt", "w", encoding="utf-8") as f:
        f.write(full_text + "\n")
    print("\n[+] Сохранено в TIAGE_DIALSEG_ALL_BASELINES_REPORT.txt")

if __name__ == "__main__":
    main()

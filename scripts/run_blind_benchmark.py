#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_blind_benchmark.py — Held-Out Dialogue Evaluation at Fixed 5% FPR Budget.
Evaluates Raw_EMA, vMF_PWPE, RollingZ_Cosine, CUSUM_Cosine, and BOCPD_Cosine across:
  (a) Gradual Topic Turns (capture rate before turn end + detection delay)
  (b) Abrupt Topic Changes (capture rate within [t_jump, t_jump+2] + delay)
  (c) Increased Within-Topic Variance (specificity / false-alarm rate)
PROJECT_BLUE_FLAX | Beacon-4 & Operator
"""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.special import gammaln
from sklearn.metrics import roc_auc_score
from sentence_transformers import SentenceTransformer

ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
BETA = 0.85
WARMUP = 5
TARGET_FPR = 0.05
SEED = 20261216

DATA_DIR = Path("data")
REP_DIR = Path("reports")

def kappa_banerjee(r, d=384):
    r = float(np.clip(r, 1e-4, 0.9999))
    return float(min((r * (d - r * r)) / max(1.0 - r * r, 1e-6), 1e6))

def prior_only_z(scores, warmup=WARMUP):
    z = np.full(len(scores), -1e9, dtype=np.float64)
    for i in range(warmup, len(scores)):
        hist = scores[1:i]
        if len(hist) >= 2:
            z[i] = (scores[i] - np.mean(hist)) / (np.std(hist) + 1e-8)
    return z

def prior_only_cusum(dists, warmup=WARMUP, slack=0.5):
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

def bocpd_student_t(dists, warmup=WARMUP, hazard=1.0 / 15.0):
    n = len(dists)
    cp_prob = np.full(n, -1e9, dtype=np.float64)
    if n <= warmup:
        return cp_prob
    mu0 = float(np.mean(dists[1:warmup])) if warmup > 1 else 0.5
    kappa0, alpha0, beta0 = 1.0, 1.0, 0.05
    R = np.array([1.0], dtype=np.float64)
    mus = np.array([mu0], dtype=np.float64)
    kappas = np.array([kappa0], dtype=np.float64)
    alphas = np.array([alpha0], dtype=np.float64)
    betas = np.array([beta0], dtype=np.float64)

    for t in range(1, n):
        x = float(dists[t])
        df = 2.0 * alphas
        scale2 = betas * (kappas + 1.0) / (alphas * kappas)
        log_pred = (
            gammaln((df + 1.0) / 2.0)
            - gammaln(df / 2.0)
            - 0.5 * np.log(df * np.pi * scale2)
            - ((df + 1.0) / 2.0) * np.log(1.0 + ((x - mus) ** 2) / (df * scale2))
        )
        pred_probs = np.exp(log_pred - np.max(log_pred))
        growth_probs = R * pred_probs * (1.0 - hazard)
        cp_mass = float(np.sum(R * pred_probs * hazard))
        new_R = np.empty(len(R) + 1, dtype=np.float64)
        new_R[0] = cp_mass
        new_R[1:] = growth_probs
        norm = float(np.sum(new_R))
        new_R = (new_R / norm) if norm > 0.0 else np.eye(1, len(new_R))[0]
        if t >= warmup:
            cp_prob[t] = float(new_R[0])

        new_kappas = np.concatenate(([kappa0], kappas + 1.0))
        new_mus = np.concatenate(([mu0], (kappas * mus + x) / (kappas + 1.0)))
        new_alphas = np.concatenate(([alpha0], alphas + 0.5))
        new_betas = np.concatenate(([beta0], betas + (kappas * ((x - mus) ** 2)) / (2.0 * (kappas + 1.0))))
        R, mus, kappas, alphas, betas = new_R, new_mus, new_kappas, new_alphas, new_betas
    return cp_prob

def compute_all_methods(vecs):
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
        "Raw_EMA": prior_only_z(ema_drift),
        "vMF_PWPE": prior_only_z(vmf_pwpe),
        "RollingZ_Cosine": prior_only_z(adj_dist),
        "CUSUM_Cosine": prior_only_cusum(adj_dist),
        "BOCPD_Cosine": bocpd_student_t(adj_dist),
    }

def paired_bootstrap_diff(a_vals, b_vals, n_boot=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(float(np.mean(a[idx] - b[idx])))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(np.mean(a - b)), float(lo), float(hi)

def main():
    t0 = time.perf_counter()
    gt_path = DATA_DIR / "heldout_ground_truth.json"
    gt_sha = hashlib.sha256(gt_path.read_bytes()).hexdigest()[:16]
    records = json.loads(gt_path.read_text(encoding="utf-8"))

    counts = Counter((r["split"], r["event_type"]) for r in records)
    print(f"[*] Загружен heldout_ground_truth.json (SHA-256: {gt_sha}): {dict(counts)}")

    all_utts = [u for r in records for u in r["utterances"]]
    print(f"[*] Кодируем {len(all_utts)} реплик ({len(records)} диалогов) моделью {ENCODER}...")
    model = SentenceTransformer(ENCODER)
    all_vecs = np.asarray(model.encode(all_utts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)

    methods = ["Raw_EMA", "vMF_PWPE", "RollingZ_Cosine", "CUSUM_Cosine", "BOCPD_Cosine"]
    cal_scores = {m: [] for m in methods}
    cal_peak_scores = {m: [] for m in methods}
    test_items = []

    offset = 0
    for r in records:
        n = len(r["utterances"])
        vecs = all_vecs[offset:offset + n]
        offset += n
        sc = compute_all_methods(vecs)
        if r["split"] == "calibration":
            for m in methods:
                valid = sc[m][WARMUP:]
                cal_scores[m].extend(valid.tolist())
                cal_peak_scores[m].append(float(np.max(valid)))
        else:
            test_items.append((r, sc))

    # Калибровка единого порога на стационарных шагах под фиксированный 5% FPR
    thresholds = {}
    achieved_cal_fpr = {}
    for m in methods:
        arr = np.asarray(cal_scores[m], dtype=np.float64)
        tau = float(np.quantile(arr, 1.0 - TARGET_FPR))
        thresholds[m] = tau
        achieved_cal_fpr[m] = float(np.mean(arr > tau))

    # Оценка по 3 классам событий
    grad_items = [(r, sc) for r, sc in test_items if r["event_type"] == "gradual_turn"]
    abr_items = [(r, sc) for r, sc in test_items if r["event_type"] == "abrupt_change"]
    var_items = [(r, sc) for r, sc in test_items if r["event_type"] == "increased_variance"]

    lines = [
        "=" * 92,
        "HELD-OUT BLINDED DIALOGUE BENCHMARK — FIXED 5% STATIONARY FALSE-ALARM BUDGET",
        f"Encoder: {ENCODER} | Beta: {BETA} | Warmup: {WARMUP} | Seed: {SEED}",
        f"Ground Truth SHA-256: {gt_sha} | Calibration Stationary Dialogues: {len(cal_peak_scores['Raw_EMA'])}",
        f"Test Counts: gradual_turn={len(grad_items)}, abrupt_change={len(abr_items)}, increased_variance={len(var_items)}",
        "=" * 92,
        "\n1. CALIBRATED THRESHOLDS (Stationary Step-Level FPR = 5.0%):",
        f"{'Method':<18} | {'Cutoff tau':>12} | {'Calib FPR':>10}",
        "-" * 48,
    ]
    for m in methods:
        lines.append(f"{m:<18} | {thresholds[m]:>12.4f} | {100.0*achieved_cal_fpr[m]:>9.2f}%")

    # (A) Gradual Turns
    lines.append("\n2. GRADUAL TOPIC TURNS (Caught Before Turn Completion t in [t_start, t_end]):")
    lines.append(f"{'Method':<18} | {'Caught% (↑)':>11} | {'Mean Delay':>11} | {'Pre-Turn FPR':>12} | {'Peak-Z AUROC':>12}")
    lines.append("-" * 74)

    grad_caught_map = {}
    for m in methods:
        tau = thresholds[m]
        caught_flags = []
        delays = []
        pre_turn_fp = []
        peak_pos = []
        for r, sc in grad_items:
            s = sc[m]
            ts, te = r["t_start"], r["t_end"]
            # Ложные тревоги до начала поворота (WARMUP .. ts-1)
            if ts > WARMUP:
                pre_turn_fp.extend((s[WARMUP:ts] > tau).tolist())
            alerts = [t for t in range(ts, te + 1) if s[t] > tau]
            if alerts:
                caught_flags.append(1.0)
                delays.append(float(alerts[0] - ts))
            else:
                caught_flags.append(0.0)
            peak_pos.append(float(np.max(s[ts:te + 1])))

        grad_caught_map[m] = caught_flags
        y_true = [0] * len(cal_peak_scores[m]) + [1] * len(peak_pos)
        y_score = cal_peak_scores[m] + peak_pos
        auroc = roc_auc_score(y_true, y_score)
        mean_delay = f"{np.mean(delays):.2f} st" if delays else "N/A"
        lines.append(
            f"{m:<18} | {100.0*np.mean(caught_flags):>10.1f}% | {mean_delay:>11} | "
            f"{100.0*np.mean(pre_turn_fp):>11.2f}% | {auroc:>12.4f}"
        )

    diff_g, lo_g, hi_g = paired_bootstrap_diff(grad_caught_map["Raw_EMA"], grad_caught_map["vMF_PWPE"])
    lines.append(f"   -> Paired Delta (Raw_EMA - vMF_PWPE) on Gradual Turns: {100.0*diff_g:+.1f} pp (95% CI: [{100.0*lo_g:+.1f}, {100.0*hi_g:+.1f}] pp)")

    # (B) Abrupt Changes
    lines.append("\n3. ABRUPT TOPIC CHANGES (Caught Within [t_jump, t_jump+2]):")
    lines.append(f"{'Method':<18} | {'Caught% (↑)':>11} | {'Mean Delay':>11} | {'Pre-Jump FPR':>12} | {'Peak-Z AUROC':>12}")
    lines.append("-" * 74)
    for m in methods:
        tau = thresholds[m]
        caught_flags = []
        delays = []
        pre_fp = []
        peak_pos = []
        for r, sc in abr_items:
            s = sc[m]
            tj = r["t_start"]
            te = min(len(s) - 1, tj + 2)
            if tj > WARMUP:
                pre_fp.extend((s[WARMUP:tj] > tau).tolist())
            alerts = [t for t in range(tj, te + 1) if s[t] > tau]
            if alerts:
                caught_flags.append(1.0)
                delays.append(float(alerts[0] - tj))
            else:
                caught_flags.append(0.0)
            peak_pos.append(float(np.max(s[tj:te + 1])))

        y_true = [0] * len(cal_peak_scores[m]) + [1] * len(peak_pos)
        y_score = cal_peak_scores[m] + peak_pos
        auroc = roc_auc_score(y_true, y_score)
        mean_delay = f"{np.mean(delays):.2f} st" if delays else "N/A"
        lines.append(
            f"{m:<18} | {100.0*np.mean(caught_flags):>10.1f}% | {mean_delay:>11} | "
            f"{100.0*np.mean(pre_fp):>11.2f}% | {auroc:>12.4f}"
        )

    # (C) Increased Within-Topic Variance (Specificity Control)
    lines.append("\n4. INCREASED WITHIN-TOPIC VARIANCE (False-Alarm Specificity Test, Lower is Better):")
    lines.append(f"{'Method':<18} | {'Step FPR (↓)':>12} | {'Any-Alarm Run% (↓)':>18}")
    lines.append("-" * 54)
    for m in methods:
        tau = thresholds[m]
        step_fp = []
        run_fp = []
        for r, sc in var_items:
            s = sc[m]
            ts = r["t_start"]
            tail = s[ts:]
            step_fp.extend((tail > tau).tolist())
            run_fp.append(float(np.any(tail > tau)))
        lines.append(f"{m:<18} | {100.0*np.mean(step_fp):>11.2f}% | {100.0*np.mean(run_fp):>17.1f}%")

    lines.append("\n" + "=" * 92)
    lines.append(f"Elapsed Runtime: {time.perf_counter() - t0:.1f}s")
    lines.append("=" * 92)

    report = "\n".join(lines)
    print("\n" + report)
    out_rep = REP_DIR / "HELDOUT_BLIND_BENCHMARK_REPORT.txt"
    out_rep.write_text(report + "\n", encoding="utf-8")
    print(f"\n[+] Отчёт сохранён в {out_rep}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
edge_metrics_benchmark.py — End-to-end Edge Hardware Benchmark for PROJECT_BLUE_FLAX.
Measures post-warmup latency (mean/p50/p95/p99), throughput, peak RSS memory, and energy estimate
including the embedding stage on legacy CPU (Intel Core i3).
"""
import os
import time
import resource
import numpy as np
from sentence_transformers import SentenceTransformer

CORPUS_FILE = "test_text.txt"
MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 250
WARMUP_CHUNKS = 50
CPU_TDP_WATTS = 35.0  # Intel Core i3-2310M / 2350M (Acer Aspire 5733Z)


def get_cpu_model():
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if "model name" in line:
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return "Unknown CPU"


def get_peak_ram_mb():
    # Linux ru_maxrss returns KiB
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss_kb / 1024.0


def load_chunks(filepath, chunk_size):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size) if text[i:i + chunk_size].strip()]


def main():
    print("=" * 68)
    print("PROJECT_BLUE_FLAX — Edge Deployment Hardware Benchmark")
    print("=" * 68)
    print(f"[*] CPU Hardware : {get_cpu_model()}")
    print(f"[*] Corpus File  : {CORPUS_FILE} (chunk_size={CHUNK_SIZE} chars)")
    print(f"[*] Model        : {MODEL_NAME} (CPU inference)")

    ram_before_model = get_peak_ram_mb()
    t0_load = time.perf_counter()
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    load_time_s = time.perf_counter() - t0_load
    ram_after_model = get_peak_ram_mb()

    chunks = load_chunks(CORPUS_FILE, CHUNK_SIZE)
    total_chunks = len(chunks)
    print(f"[*] Total Chunks : {total_chunks} (Warmup: first {WARMUP_CHUNKS} chunks)")
    print(f"[*] Model Load   : {load_time_s:.2f} s | RAM after load: {ram_after_model:.1f} MB")

    # Streaming vMF state (online causal normalization: strictly prior chunks only)
    mu = None
    alpha = 0.15
    surprisal_history = []
    events_detected = 0

    emb_times_ms = []
    vmf_times_ms = []
    e2e_times_ms = []

    print("\n[*] Running streaming end-to-end pass (Embedding + vMF PWPE)...")
    for idx, chunk in enumerate(chunks):
        t_start = time.perf_counter()

        # 1. Embedding stage (un-cached, real-time single-chunk inference)
        t_emb0 = time.perf_counter()
        vec = model.encode(chunk, normalize_embeddings=True, show_progress_bar=False)
        t_emb1 = time.perf_counter()

        # 2. vMF / PWPE causal streaming update
        t_vmf0 = time.perf_counter()
        if mu is None:
            mu = vec.copy()
            r_bar = 1.0
            surprisal = 0.0
        else:
            cos_sim = float(np.dot(vec, mu))
            # Online precision kappa approximation in 384D
            r_bar = 0.9 * getattr(main, "_r_bar", 0.85) + 0.1 * max(0.0, cos_sim)
            main._r_bar = r_bar
            d = vec.shape[0]
            kappa = (r_bar * (d - r_bar ** 2)) / max(1e-6, (1.0 - r_bar ** 2))
            kappa = min(kappa, 500.0)
            surprisal = kappa * (1.0 - cos_sim)

            # Causal Z-score using strictly prior history (0 .. idx-1)
            if len(surprisal_history) >= WARMUP_CHUNKS:
                mean_s = float(np.mean(surprisal_history))
                std_s = float(np.std(surprisal_history)) + 1e-8
                z_score = (surprisal - mean_s) / std_s
                if z_score > 2.5:
                    events_detected += 1

            # Update mean direction
            mu = (1.0 - alpha) * mu + alpha * vec
            mu /= (np.linalg.norm(mu) + 1e-12)

        surprisal_history.append(surprisal)
        t_vmf1 = time.perf_counter()

        # Record post-warmup timings only (as requested by D. Friedman)
        if idx >= WARMUP_CHUNKS:
            emb_ms = (t_emb1 - t_emb0) * 1000.0
            vmf_ms = (t_vmf1 - t_vmf0) * 1000.0
            e2e_ms = (t_vmf1 - t_start) * 1000.0
            emb_times_ms.append(emb_ms)
            vmf_times_ms.append(vmf_ms)
            e2e_times_ms.append(e2e_ms)

    peak_ram_mb = get_peak_ram_mb()
    emb_arr = np.array(emb_times_ms)
    vmf_arr = np.array(vmf_times_ms)
    e2e_arr = np.array(e2e_times_ms)

    total_eval_s = float(np.sum(e2e_arr)) / 1000.0
    throughput_chunks_s = len(e2e_arr) / total_eval_s
    throughput_chars_s = (len(e2e_arr) * CHUNK_SIZE) / total_eval_s
    est_energy_mj_per_chunk = CPU_TDP_WATTS * float(np.mean(e2e_arr))  # W * ms = mJ

    print("\n" + "=" * 68)
    print(f"POST-WARMUP RESULTS (evaluated on {len(e2e_arr)} streaming chunks)")
    print("=" * 68)
    print(f"1. Embedding Latency : mean={np.mean(emb_arr):.2f} ms | p50={np.percentile(emb_arr, 50):.2f} ms | p95={np.percentile(emb_arr, 95):.2f} ms")
    print(f"2. vMF Math Latency  : mean={np.mean(vmf_arr):.4f} ms | p50={np.percentile(vmf_arr, 50):.4f} ms | p95={np.percentile(vmf_arr, 95):.4f} ms")
    print(f"3. End-to-End Latency: mean={np.mean(e2e_arr):.2f} ms | p50={np.percentile(e2e_arr, 50):.2f} ms | p95={np.percentile(e2e_arr, 95):.2f} ms | p99={np.percentile(e2e_arr, 99):.2f} ms")
    print(f"4. Throughput        : {throughput_chunks_s:.2f} chunks/sec ({throughput_chars_s:.0f} chars/sec)")
    print(f"5. Peak Memory (RSS) : {peak_ram_mb:.1f} MB (baseline Python: {ram_before_model:.1f} MB)")
    print(f"6. Est. CPU Energy   : ~{est_energy_mj_per_chunk:.1f} mJ / chunk (at {CPU_TDP_WATTS:.0f}W nominal TDP)")
    print(f"7. Causal Events     : {events_detected} alerts flagged (strictly prior-chunk normalization)")
    print("=" * 68)


if __name__ == "__main__":
    main()


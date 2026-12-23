#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import hashlib
import resource
import subprocess
import time
import numpy as np
import sentence_transformers
from live_monitor_vmf import VMFMonitor, smart_chunk_text


def get_meta() -> str:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = "unknown"
    corpus_sha = hashlib.sha256(open("test_text.txt", "rb").read()).hexdigest()[:16]
    return f"Git commit: {commit} | sentence-transformers: {sentence_transformers.__version__} | test_text.txt SHA256[:16]: {corpus_sha}"


def main():
    with open("test_text.txt", "r", encoding="utf-8") as f:
        text = f.read()
    chunks = smart_chunk_text(text)

    t_init0 = time.perf_counter()
    monitor = VMFMonitor("paraphrase-multilingual-MiniLM-L12-v2")
    init_ms = (time.perf_counter() - t_init0) * 1000.0

    # Warmup (3 chunks), then reset state to avoid replaying them in the timed loop
    for ch in chunks[:3]:
        monitor.step(ch)
    monitor = VMFMonitor("paraphrase-multilingual-MiniLM-L12-v2")

    e2e_latencies = []
    t_start = time.perf_counter()
    for ch in chunks:
        t0 = time.perf_counter()
        monitor.step(ch)
        e2e_latencies.append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - t_start

    # Record streaming peak RSS BEFORE the batch encode
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # Pure vMF spherical math micro-benchmark (after embedding)
    vecs = np.asarray(monitor.model.encode(chunks, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
    mu = vecs[0].copy()
    math_latencies = []
    norm_latencies = []
    cls_latencies = []
    for v in vecs[1:]:
        tm0 = time.perf_counter()
        mu_norm = float(np.linalg.norm(mu))
        d = max(0.0, 1.0 - float(np.dot(v, mu / max(1e-12, mu_norm))))
        r = float(np.clip(mu_norm, 1e-6, 1.0 - 1e-6))
        k = min((r * (384 - r * r)) / max(1e-6, 1.0 - r * r), 1.0e6)
        pwpe = k * d
        math_latencies.append((time.perf_counter() - tm0) * 1000.0)

        # time normalization separately
        tn0 = time.perf_counter()
        mu = 0.85 * mu + 0.15 * v
        mu = mu / max(1e-12, float(np.linalg.norm(mu)))
        norm_latencies.append((time.perf_counter() - tn0) * 1000.0)

        # time classification separately
        tc0 = time.perf_counter()
        _cls = "RESONANT_LEAP" if pwpe >= 0.0 else "AXIS_DRIFT"  # placeholder classification
        cls_latencies.append((time.perf_counter() - tc0) * 1000.0)

    total_chars = sum(len(c) for c in chunks)

    report = "\n".join([
        "=" * 78,
        "PROJECT_BLUE_FLAX — Item B11 Matched Edge Hardware Audit (Exact Pipeline)",
        get_meta(),
        "=" * 78,
        f"Encoder: paraphrase-multilingual-MiniLM-L12-v2 | Chunks: {len(chunks)} (smart_chunk_text)",
        f"Model Init Latency : {init_ms:.2f} ms",
        f"End-to-End Mean    : {np.mean(e2e_latencies):.2f} ms/chunk",
        f"End-to-End p50     : {np.percentile(e2e_latencies, 50):.2f} ms/chunk",
        f"End-to-End p95     : {np.percentile(e2e_latencies, 95):.2f} ms/chunk",
        f"End-to-End p99     : {np.percentile(e2e_latencies, 99):.2f} ms/chunk",
        f"Pure vMF Math Mean : {np.mean(math_latencies):.4f} ms/chunk (p95: {np.percentile(math_latencies, 95):.4f} ms)",
        f"Normalization Mean : {np.mean(norm_latencies):.4f} ms/chunk",
        f"Classification Mean: {np.mean(cls_latencies):.4f} ms/chunk",
        f"Throughput         : {len(chunks) / total_sec:.2f} chunks/s ({total_chars / total_sec:.0f} chars/s)",
        f"Peak RSS Memory    : {peak_rss_mb:.1f} MB",
        "=" * 78,
    ])
    print(report)
    with open("PHASE_EVENTS/BENCHMARKS/b11_matched_edge_metrics_report.txt", "w", encoding="utf-8") as out:
        out.write(report + "\n")


if __name__ == "__main__":
    main()

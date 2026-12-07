#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scripts/audit_b11_edge_matched.py — Response to Daniel Friedman Review Item B11.
Benchmarks the EXACT evaluated pipeline (paraphrase-multilingual-MiniLM-L12-v2 +
smart_chunk_text + live VMFMonitor) on test_text.txt (315 chunks), reporting
post-warmup mean, p50, p95, p99 latencies, pure vMF math overhead, and peak RSS.
"""
import resource
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from live_monitor_vmf import smart_chunk_text, VMFMonitor


def main():
    t_start = time.perf_counter()
    with open("test_text.txt", "r", encoding="utf-8") as f:
        raw = f.read()
    chunks = smart_chunk_text(raw)

    model_name = "paraphrase-multilingual-MiniLM-L12-v2"
    model = SentenceTransformer(model_name, device="cpu", local_files_only=True)
    monitor = VMFMonitor(model, beta=0.85, warmup=5, z_threshold=2.0, window=500, z_mode="rolling")

    # Warmup (first 10 chunks)
    for ch in chunks[:10]:
        vec = model.encode(ch, normalize_embeddings=True, show_progress_bar=False)
        monitor.step(vec)

    # Measured post-warmup pass (305 chunks)
    e2e_ms, embed_ms, math_ms, char_lens = [], [], [], []
    for ch in chunks[10:]:
        t0 = time.perf_counter()
        vec = model.encode(ch, normalize_embeddings=True, show_progress_bar=False)
        t1 = time.perf_counter()
        monitor.step(vec)
        t2 = time.perf_counter()

        embed_ms.append((t1 - t0) * 1000.0)
        math_ms.append((t2 - t1) * 1000.0)
        e2e_ms.append((t2 - t0) * 1000.0)
        char_lens.append(len(ch))

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    total_sec = time.perf_counter() - t_start
    mean_e2e = float(np.mean(e2e_ms))
    throughput_chunks = 1000.0 / max(1e-6, mean_e2e)
    throughput_chars = float(np.mean(char_lens)) * throughput_chunks

    report = "\n".join([
        "=" * 84,
        "PROJECT_BLUE_FLAX — Item B11 Audit: Matched Pipeline Edge Hardware Benchmark",
        f"Encoder: {model_name} | Chunker: smart_chunk_text ({len(chunks)} chunks)",
        "=" * 84,
        f"Post-Warmup Measured Chunks : {len(e2e_ms)} (after 10 warmup chunks)",
        f"End-to-End Latency Mean     : {mean_e2e:.2f} ms/chunk",
        f"End-to-End Latency p50      : {float(np.percentile(e2e_ms, 50)):.2f} ms/chunk",
        f"End-to-End Latency p95      : {float(np.percentile(e2e_ms, 95)):.2f} ms/chunk",
        f"End-to-End Latency p99      : {float(np.percentile(e2e_ms, 99)):.2f} ms/chunk",
        f"Pure vMF Math Mean / p95    : {float(np.mean(math_ms)):.3f} ms / {float(np.percentile(math_ms, 95)):.3f} ms ({float(np.mean(math_ms))/mean_e2e*100:.2f}% of E2E)",
        f"Sustained Throughput        : {throughput_chunks:.2f} chunks/s ({throughput_chars:.0f} chars/s)",
        f"Peak Process Memory (RSS)   : {peak_rss_mb:.1f} MB (CPU-only, offline)",
        f"Total Benchmark Wall-Time   : {total_sec:.2f} s",
        "=" * 84,
    ])
    print(report)
    with open("PHASE_EVENTS/BENCHMARKS/b11_matched_edge_metrics_report.txt", "w", encoding="utf-8") as out:
        out.write(report + "\n")


if __name__ == "__main__":
    main()

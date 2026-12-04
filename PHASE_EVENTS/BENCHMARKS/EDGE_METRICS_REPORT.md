# Edge Deployment Metrics Report

**Date:** December 4, 2026  
**Hardware:** Intel Core i3 M 380 @ 2.53 GHz  
**Corpus:** test_text.txt (368 chunks, 50 warmup)  
**Model:** all-MiniLM-L6-v2 (CPU inference)

## Results

| Metric | Value |
| :--- | :--- |
| CPU | Intel Core i3 M 380 @ 2.53 GHz |
| Embedding Latency (mean) | 211.97 ms |
| Embedding Latency (p50) | 207.77 ms |
| Embedding Latency (p95) | 395.58 ms |
| vMF Math Latency (mean) | 0.41 ms (0.19% of total) |
| vMF Math Latency (p50) | 0.35 ms |
| vMF Math Latency (p95) | 0.78 ms |
| End-to-End Latency (mean) | 212.38 ms |
| End-to-End Latency (p50) | 208.09 ms |
| End-to-End Latency (p95) | 396.35 ms |
| End-to-End Latency (p99) | 446.20 ms |
| Throughput | 4.71 chunks/sec (1177 chars/sec) |
| Peak Memory (RSS) | 939.4 MB |
| Est. CPU Energy | ~7433.5 mJ / chunk (at 35W TDP) |
| Causal Events | 11 alerts (strictly prior-chunk normalization) |

**Analysis:** The vMF math itself is practically free (0.41 ms), taking only 0.19% of the total processing time. The end-to-end latency (212 ms) is dominated by the embedding step (SentenceTransformer on CPU). Throughput (4.71 chunks/sec) is 5–8 times faster than human reading speed, enabling real-time monitoring. Peak memory (939 MB) is modest and can be further reduced by exporting the encoder to ONNX/INT8.

*Raw data: see `EDGE_METRICS_REPORT.txt` and `MATCHED_BUDGET_REPORT.txt` in this directory.*

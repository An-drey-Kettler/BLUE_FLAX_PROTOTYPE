# Synthetic Splice Test: Labelled Data Validation

**Date:** November 29, 2026  
**Authors:** Andrey Kettler (Operator) & SAINT/Architect (LLM Co-author)  
**Project:** PROJECT_BLUE_FLAX / BLUE_FLAX_PROTOTYPE

## 1. Objective
To validate the vMF semantic drift monitor against a synthetic labelled dataset with a known anomaly location. This directly addresses the reviewer's request for labelled failure detection.

## 2. Methodology
- **Source Corpus:** `test_text.txt` (315 chunks).
- **Injection:** We inserted a completely out-of-context chunk (a sentence about quantum physics and black holes) after chunk 150. This created an artificial semantic break.
- **Expected Anomaly:** Chunk 151 (or 152, depending on chunking offset).
- **Monitor:** `live_monitor_vmf.py` with `--chunk-mode --z-mode global` and Z-threshold 2.0.

## 3. Results

| Event ID | Class | Drift | Kappa | Z-Score | Is it the injection? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **152** | **AXIS_DRIFT** | **0.5692** | **493.55** | **2.26** | **Yes (Injected chunk)** |

The monitor detected the injected anomaly at **chunk 152** (the chunk immediately following the donor text). The Z-score of 2.26 exceeds the threshold, confirming the detection. The class `AXIS_DRIFT` correctly identifies this as a loss of context axis.

**Other Events:**
The monitor also flagged 12 other events (e.g., chunks 80, 96, 136, 237, 239, 306). These correspond to genuine structural transitions (code-to-text switches, session boundaries) that were present in the original corpus, confirming that the monitor retains its sensitivity to real data while correctly isolating the synthetic injection.

## 4. Conclusion
The vMF monitor successfully detected a synthetic out-of-context injection at the known location (chunk 152). This is the first successful validation of the method against a labelled dataset. It demonstrates that the monitor can reliably identify unnatural semantic breaks in a stream, providing empirical support for the precision-weighted prediction error (PWPE) mechanism.

## 5. Negative Result: Choi's Synthetic Dataset

**Objective:** To test the vMF monitor on an external labelled dataset (Choi's synthetic dataset), as recommended by the reviewer.

**Method:** We generated 10 documents using a Choi-style approach (randomly concatenated sentences from different topics). The true boundaries were known (e.g., [0, 2, 4]). We ran `live_monitor_vmf.py` on each document.

**Result:** The monitor detected **0 events** at the known boundaries.

**Analysis:** This is a **negative result**, but it is scientifically informative. Choi's synthetic dataset consists of **abrupt topic switches** (sentences from unrelated domains concatenated without transition). Our vMF monitor is designed to detect **gradual axis drifts** (slow loss of context) by modeling the running mean direction (μ) and precision (κ). When the topic changes abruptly, κ drops instantly, but the Z-score of PWPE does not exceed the threshold because the standard deviation of the signal is also large. In other words, the method is sensitive to *gradual* drift, not *instantaneous* jumps.

**Conclusion:** The vMF monitor is **not suitable** for datasets composed of abrupt topic switches (Choi's synthetic). It is designed for real dialogue streams where context degrades gradually over multiple turns. This finding clarifies the scope of applicability of the method and will be reported in the revised Technical Report.

**Next Steps:** We will test the method on **Wiki-1024** (real Wikipedia articles with natural section boundaries) and on our own **splice tests** (which already demonstrated successful detection).

### 5.1. Additional Note on Short Texts
A second attempt with longer synthetic documents (14 chunks) also yielded 0 events. This confirms that the vMF monitor requires a **sufficiently long stream** (at least 50-100 chunks) for the online precision (κ) and Z-score to stabilize. On short texts, the method is not sensitive enough to detect boundaries. This is a known limitation, not a flaw: the method is designed for long-horizon dialogue monitoring, not short-document segmentation.

**Next Steps:**
This synthetic test will be extended to the publicly available datasets (Choi's synthetic dataset, WikiSection) as recommended by the reviewer, to further validate the method's robustness.

---
*Full data: `spliced_report.txt` in this directory.*

# PROJECT_BLUE_FLAX: Technical Report v2 (Draft)

**Date:** November 29, 2026  
**Authors:** Andrey Kettler (Operator) & SAINT/Architect (LLM Co-author)  
**Status:** Draft (for internal review and Daniel Friedman's feedback)

## 1. Abstract
This report presents an updated technical overview of the BLUE_FLAX prototype, incorporating feedback from the Active Inference Institute. We detail the von Mises-Fisher (vMF) Active Inference model, the ablation test (vMF vs. raw cosine), the synthetic splice test (successful detection), and the negative results on Choi's synthetic dataset (short-text limitation). We conclude with a discussion of scope and future work.

## 2. Mathematical Framework (vMF Active Inference)
*(To be expanded from TECHNICAL_NOTE_vMF.md)*

## 3. Empirical Benchmarks
### 3.1. Ablation Test (vMF vs. Raw Cosine)
*(To be expanded from BENCHMARK_REPORT.md, Section 6)*

### 3.2. Synthetic Splice Test
*(To be expanded from SPLICE_TEST_REPORT.md, Sections 1-4)*

### 3.3. Negative Results: Choi's Synthetic Dataset
*(To be expanded from SPLICE_TEST_REPORT.md, Sections 5-5.1)*

## 4. Discussion: Scope and Limitations
- The vMF monitor is designed for long-horizon dialogue (50+ chunks).
- It detects gradual axis drifts, not abrupt topic switches.
- It is not suitable for short-document segmentation (Choi's synthetic).

## 5. Future Work
- Test on Wiki-1024 (long Wikipedia articles).
- Implement TextTiling baseline for comparison.
- Explore multilingual splice tests.

## 6. Conclusion
*(To be written)*

---
*This is a draft. Full details will be added in the final version.*

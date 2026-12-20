import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sentence_transformers import SentenceTransformer
from live_monitor_vmf import VMFMonitor, smart_chunk_text

TEST_FILE = "test_text.txt"
ENCODER = "paraphrase-multilingual-MiniLM-L12-v2"
WARMUP = 5
Z_THRESHOLD = 2.0
DONOR_TEXT = (
    "This is a completely out-of-context sentence about quantum physics "
    "and black holes. It has nothing to do with the current dialogue."
)


class CachedEncoder:
    """Обертка для мгновенной отдачи предвычисленных эмбеддингов без повторного прогона CPU."""

    def __init__(self, emb_map):
        self.emb_map = emb_map
    def get_embedding_dimension(self): return 384

    def encode(self, texts, **kwargs):
        return np.array([self.emb_map[t] for t in texts])


def run_splice_test(cached_model, chunks, insert_pos):
    if insert_pos >= len(chunks):
        return None, None, None

    spliced_chunks = chunks[:insert_pos] + [DONOR_TEXT] + chunks[insert_pos:]
    mon = VMFMonitor(
        cached_model,
        beta=0.85,
        warmup=WARMUP,
        z_threshold=Z_THRESHOLD,
        window=500,
        z_mode="global",
    )

    events = []
    z_scores = []
    for i, ch in enumerate(spliced_chunks):
        res = mon.step(ch)
        z_scores.append(float(res["z"]))
        if res["cls"] in ("RESONANT_LEAP", "AXIS_DRIFT"):
            events.append(i)

    return events, z_scores, insert_pos


def main():
    print(f"[*] Reading {TEST_FILE}...")
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = smart_chunk_text(text)
    print(f"[*] Total chunks: {len(chunks)}")

    print("[*] Loading model and precomputing embeddings once...")
    raw_model = SentenceTransformer(ENCODER)
    unique_texts = list(set(chunks + [DONOR_TEXT]))
    vectors = raw_model.encode(unique_texts, show_progress_bar=True)
    cached_model = CachedEncoder(dict(zip(unique_texts, vectors)))

    # Hidden randomized sites (Item 18): 17 sites in [60, 300), seed fixed for reproducibility
    rng_sites = np.random.default_rng(42)
    test_positions = sorted(rng_sites.choice(np.arange(60, 300), size=17, replace=False).tolist())    

    y_true = []
    y_scores = []
    entry_zs = []
    recovery_zs = []
    false_alarm_zs = []

    for pos in test_positions:
        events, z_scores, true_pos = run_splice_test(cached_model, chunks, pos)
        if events is None:
            continue

        # Equal windows: positive uses the entry Z only (no max over pair)
        injection_z = z_scores[true_pos]
        y_true.append(1)
        y_scores.append(injection_z)
        entry_zs.append(z_scores[true_pos])
        recovery_zs.append(z_scores[true_pos + 1] if true_pos + 1 < len(z_scores) else 0.0)

        # Equal windows for negatives: one score per position (outside +/- 2)
        for i, z_val in enumerate(z_scores):
            if abs(i - true_pos) > 2:
                y_true.append(0)
                y_scores.append(z_val)
                false_alarm_zs.append(z_val)

    auroc = roc_auc_score(y_true, y_scores)
    auprc = average_precision_score(y_true, y_scores)

    # --- Binary (Z >= Z_THRESHOLD) metrics from the SAME trace ---
    y_pred_binary = (np.asarray(y_scores) >= Z_THRESHOLD).astype(int)
    binary_auroc = roc_auc_score(y_true, y_pred_binary)
    y_true_arr = np.asarray(y_true)
    tp = int(np.sum((y_true_arr == 1) & (y_pred_binary == 1)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred_binary == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred_binary == 0)))
    tn = int(np.sum((y_true_arr == 0) & (y_pred_binary == 0)))
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    print(f"\n[*] AUROC (continuous, ranking): {auroc:.4f}")
    print(f"[*] AUPRC (continuous): {auprc:.4f}")
    print(f"[*] Binary AUROC (Z >= {Z_THRESHOLD}): {binary_auroc:.4f}")
    print(f"[*] At Z >= {Z_THRESHOLD}: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    print(f"[*] recall={recall:.4f}, FPR={fpr:.4f}")
    print(f"[*] Entry Z    mean: {np.mean(entry_zs):.4f} | p50: {np.percentile(entry_zs, 50):.4f}")
    print(f"[*] Recovery Z mean: {np.mean(recovery_zs):.4f} | p50: {np.percentile(recovery_zs, 50):.4f}")
    print(f"[*] False alarms (Z >= {Z_THRESHOLD}): {sum(1 for z in false_alarm_zs if z >= Z_THRESHOLD)} / {len(false_alarm_zs)}")
    print(f"[*] Total samples: {len(y_true)} | Positives: {sum(y_true)}")
    print(f"[*] Randomized sites (seed=42): {test_positions}")

if __name__ == "__main__":
    main()


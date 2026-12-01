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

    test_positions = list(range(60, 301, 15))  # 17 позиций после прогрева (60..300)

    y_true = []
    y_scores = []

    for pos in test_positions:
        events, z_scores, true_pos = run_splice_test(cached_model, chunks, pos)
        if events is None:
            continue

        # Пик Z-score на самой вставке или сразу при выходе из неё (true_pos .. true_pos+1)
        injection_peak_z = max(z_scores[true_pos : true_pos + 2])
        y_true.append(1)
        y_scores.append(injection_peak_z)

        # Все остальные чанки прогона (вне зоны вставки +/- 2) — честный фон
        for i, z_val in enumerate(z_scores):
            if abs(i - true_pos) > 2:
                y_true.append(0)
                y_scores.append(z_val)

    auroc = roc_auc_score(y_true, y_scores)
    auprc = average_precision_score(y_true, y_scores)
    print(f"\n[*] AUROC (post-warmup 60..300): {auroc:.4f}")
    print(f"[*] AUPRC (post-warmup 60..300): {auprc:.4f}")
    print(f"[*] Total samples: {len(y_true)} | Positives: {sum(y_true)}")


if __name__ == "__main__":
    main()


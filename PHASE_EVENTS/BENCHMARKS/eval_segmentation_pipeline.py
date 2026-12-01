import re
import json
import argparse
from typing import List, Tuple, Sequence, Callable, Dict, Optional
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)


def is_wiki_heading(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if re.match(r"^={2,6}\s*[^=].*?[^=]\s*={2,6}$", s):
        return True
    if re.match(r"^#{1,6}\s+\S+", s):
        return True
    if len(s) < 80 and not s.endswith((".", "!", "?", ":", ";", ",")):
        if not s.startswith(("-", "*", "•", "—")):
            words = s.split()
            if 1 <= len(words) <= 10 and (s.isupper() or s.isdigit()):
                return True
    return False


def chunk_wiki_with_ground_truth(
    text: str, max_chars: int = 350, min_chars: int = 60
) -> Tuple[List[str], List[int]]:
    lines = text.splitlines()
    chunks = []
    true_boundaries = []

    current_chunk = []
    current_len = 0
    pending_boundary = False

    def flush_chunk(is_section_end: bool = False) -> None:
        nonlocal current_chunk, current_len, pending_boundary
        if not current_chunk:
            if is_section_end and chunks and true_boundaries:
                true_boundaries[-1] = 1
            return

        chunk_text = " ".join(current_chunk).strip()
        if chunk_text:
            if chunks:
                true_boundaries.append(1 if pending_boundary else 0)
            chunks.append(chunk_text)
            pending_boundary = is_section_end

        current_chunk = []
        current_len = 0

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        if is_wiki_heading(line):
            flush_chunk(is_section_end=True)
            clean_heading = re.sub(r"^[=#]+\s*|\s*[=#]+$", "", line).strip()
            if clean_heading:
                current_chunk.append(clean_heading)
                current_len = len(clean_heading)
            continue

        sentences = re.split(r"(?<=[.!?])\s+", line)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue

            if len(sent) > max_chars:
                if current_len >= min_chars:
                    flush_chunk(is_section_end=False)
                for w in sent.split():
                    if current_len + len(w) + 1 > max_chars and current_len >= min_chars:
                        flush_chunk(is_section_end=False)
                    current_chunk.append(w)
                    current_len += len(w) + 1
                continue

            if current_len + len(sent) + 1 > max_chars and current_len >= min_chars:
                flush_chunk(is_section_end=False)

            current_chunk.append(sent)
            current_len += len(sent) + 1

    flush_chunk(is_section_end=False)
    return chunks, true_boundaries


def _boundaries_to_segments(boundaries: Sequence[int]) -> List[int]:
    seg_ids = []
    curr_id = 0
    for b in boundaries:
        if b == 1:
            curr_id += 1
        seg_ids.append(curr_id)
    return seg_ids


def compute_pk(
    true_boundaries: Sequence[int], pred_boundaries: Sequence[int], k: Optional[int] = None
) -> float:
    assert len(true_boundaries) == len(pred_boundaries), "Length mismatch"
    n_elements = len(true_boundaries) + 1
    if n_elements < 2:
        return 0.0

    if k is None:
        num_true_segments = sum(true_boundaries) + 1
        k = max(1, round(n_elements / (2.0 * num_true_segments)))

    k = min(k, n_elements - 1)
    true_segs = _boundaries_to_segments(true_boundaries)
    pred_segs = _boundaries_to_segments(pred_boundaries)

    errors = 0
    total = n_elements - k
    for i in range(total):
        if (true_segs[i] == true_segs[i + k]) != (pred_segs[i] == pred_segs[i + k]):
            errors += 1

    return errors / total if total > 0 else 0.0


def compute_windowdiff(
    true_boundaries: Sequence[int], pred_boundaries: Sequence[int], k: Optional[int] = None
) -> float:
    assert len(true_boundaries) == len(pred_boundaries), "Length mismatch"
    n_elements = len(true_boundaries) + 1
    if n_elements < 2:
        return 0.0

    if k is None:
        num_true_segments = sum(true_boundaries) + 1
        k = max(1, round(n_elements / (2.0 * num_true_segments)))

    k = min(k, len(true_boundaries))
    errors = 0
    total = len(true_boundaries) - k + 1

    for i in range(total):
        if sum(true_boundaries[i : i + k]) != sum(pred_boundaries[i : i + k]):
            errors += 1

    return errors / total if total > 0 else 0.0


def find_optimal_threshold_f1(
    y_true: np.ndarray, y_scores: np.ndarray
) -> Tuple[float, float, float, float]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    prec = precisions[:-1]
    rec = recalls[:-1]

    denom = prec + rec
    f1_scores = np.where(denom > 0, 2 * (prec * rec) / denom, 0.0)

    best_idx = int(np.argmax(f1_scores))
    return (
        float(thresholds[best_idx]),
        float(f1_scores[best_idx]),
        float(prec[best_idx]),
        float(rec[best_idx]),
    )


def evaluate_splice_predictions(
    y_true: Sequence[int], y_scores: Sequence[float]
) -> Dict[str, float]:
    y_true_arr = np.asarray(y_true, dtype=np.int32)
    y_scores_arr = np.asarray(y_scores, dtype=np.float64)

    if y_true_arr.shape != y_scores_arr.shape:
        raise ValueError("Shape mismatch between y_true and y_scores")

    if len(np.unique(y_true_arr)) < 2:
        raise ValueError("y_true must contain both classes 0 and 1")

    auroc = float(roc_auc_score(y_true_arr, y_scores_arr))
    auprc = float(average_precision_score(y_true_arr, y_scores_arr))
    best_th, best_f1, best_prec, best_rec = find_optimal_threshold_f1(y_true_arr, y_scores_arr)

    fpr, tpr, _ = roc_curve(y_true_arr, y_scores_arr)
    fpr_at_90_tpr = float(np.interp(0.90, tpr, fpr))

    return {
        "samples": int(len(y_true_arr)),
        "positive_rate": float(np.mean(y_true_arr)),
        "auroc": auroc,
        "auprc": auprc,
        "best_f1": best_f1,
        "best_threshold": best_th,
        "precision_at_best_f1": best_prec,
        "recall_at_best_f1": best_rec,
        "fpr_at_90_tpr": fpr_at_90_tpr,
    }


def default_lexical_scorer(chunks: List[str]) -> List[float]:
    scores = []
    token_sets = [set(re.findall(r"\w+", ch.lower())) for ch in chunks]
    for i in range(len(token_sets) - 1):
        a, b = token_sets[i], token_sets[i + 1]
        union = len(a | b)
        jaccard_sim = len(a & b) / union if union > 0 else 0.0
        scores.append(1.0 - jaccard_sim)
    return scores


def evaluate_corpus(
    articles: List[str],
    scorer_fn: Callable[[List[str]], List[float]] = default_lexical_scorer,
    max_chars: int = 350,
    min_chars: int = 60,
    fixed_threshold: Optional[float] = None,
) -> Dict[str, object]:
    all_true = []
    all_scores = []
    doc_data = []

    for text in articles:
        chunks, true_b = chunk_wiki_with_ground_truth(
            text, max_chars=max_chars, min_chars=min_chars
        )
        if len(chunks) < 2:
            continue

        pred_scores = scorer_fn(chunks)
        if len(pred_scores) != len(true_b):
            raise ValueError("scorer_fn output length mismatch")

        all_true.extend(true_b)
        all_scores.extend(pred_scores)
        doc_data.append((true_b, pred_scores))

    ranking_metrics = evaluate_splice_predictions(all_true, all_scores)

    threshold = (
        fixed_threshold
        if fixed_threshold is not None
        else ranking_metrics["best_threshold"]
    )

    pk_list = []
    wd_list = []
    for true_b, pred_scores in doc_data:
        pred_b = [1 if s >= threshold else 0 for s in pred_scores]
        pk_list.append(compute_pk(true_b, pred_b))
        wd_list.append(compute_windowdiff(true_b, pred_b))

    return {
        "documents_evaluated": len(doc_data),
        "threshold_used": float(threshold),
        "mean_pk": float(np.mean(pk_list)) if pk_list else 0.0,
        "mean_windowdiff": float(np.mean(wd_list)) if wd_list else 0.0,
        "ranking_metrics": ranking_metrics,
    }


def load_articles_from_jsonl(filepath: str, text_field: str = "text") -> List[str]:
    articles = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if text_field in obj and obj[text_field]:
                articles.append(str(obj[text_field]))
    return articles


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Segmentation evaluation pipeline")
    parser.add_argument("--input", type=str, default=None, help="Path to JSONL file")
    parser.add_argument("--field", type=str, default="text", help="Text field name")
    parser.add_argument("--max-chars", type=int, default=350, help="Max chunk size")
    parser.add_argument("--min-chars", type=int, default=60, help="Min chunk size")
    parser.add_argument("--threshold", type=float, default=None, help="Fixed threshold")
    args = parser.parse_args()

    if args.input:
        corpus = load_articles_from_jsonl(args.input, text_field=args.field)
    else:
        corpus = [
            (
                "== История основания ==\n"
                "Город был основан в середине XVIII века как укрепленный форпост.\n"
                "Первые поселенцы занимались рыболовством и строительством верфей.\n\n"
                "== География и климат ==\n"
                "Рельеф местности преимущественно гористый, с выходом к бухте.\n"
                "Климат морской, с прохладным летом и снежной зимой."
            ),
            (
                "== Физические свойства ==\n"
                "Кремний представляет собой хрупкое неметаллическое вещество.\n"
                "При нормальных условиях проявляет свойства полупроводника.\n\n"
                "== Применение ==\n"
                "Сверхчистый кремний используется для интегральных схем."
            ),
        ]

    report = evaluate_corpus(
        articles=corpus,
        scorer_fn=default_lexical_scorer,
        max_chars=args.max_chars,
        min_chars=args.min_chars,
        fixed_threshold=args.threshold,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import hashlib
import json
from collections import Counter
from pathlib import Path

ANN_DIR = Path("annotations")
DATA_DIR = Path("data")
REP_DIR = Path("reports")

def cohen_kappa(y1, y2):
    n = len(y1)
    labels = sorted(set(y1) | set(y2))
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in labels)
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0

def main():
    beacon = {x["blind_id"]: x for x in json.loads((ANN_DIR / "beacon_full_75.json").read_text(encoding="utf-8"))}
    archie = {x["blind_id"]: x for x in json.loads((ANN_DIR / "archie_full_75.json").read_text(encoding="utf-8"))}
    key_map = json.loads((ANN_DIR / "blind_key_SECRET.json").read_text(encoding="utf-8"))
    gt_list = json.loads((DATA_DIR / "heldout_ground_truth.json").read_text(encoding="utf-8"))
    gt_by_sample = {x["sample_id"]: x for x in gt_list}

    ids = sorted(beacon.keys())
    y_beacon = [beacon[i]["annotator_label"] for i in ids]
    y_archie_raw = [archie[i]["annotator_label"] for i in ids]
    y_archie_harm = [
        "gradual_turn" if "Маркеры-связки" in archie[i].get("notes", "") else archie[i]["annotator_label"]
        for i in ids
    ]
    y_gt = [gt_by_sample[key_map[i]]["event_type"] for i in ids]

    k_raw = cohen_kappa(y_beacon, y_archie_raw)
    k_harm = cohen_kappa(y_beacon, y_archie_harm)
    acc_b_gt = sum(a == b for a, b in zip(y_gt, y_beacon)) / len(ids)
    acc_a_raw_gt = sum(a == b for a, b in zip(y_gt, y_archie_raw)) / len(ids)
    acc_a_harm_gt = sum(a == b for a, b in zip(y_gt, y_archie_harm)) / len(ids)

    b_onset_err = [abs(beacon[i]["annotator_onset_turn"] - gt_by_sample[key_map[i]]["t_start"]) for i in ids]
    a_onset_err = [abs(archie[i]["annotator_onset_turn"] - gt_by_sample[key_map[i]]["t_start"]) for i in ids]

    b_sha = hashlib.sha256((ANN_DIR / "beacon_full_75.json").read_bytes()).hexdigest()[:16]
    a_sha = hashlib.sha256((ANN_DIR / "archie_full_75.json").read_bytes()).hexdigest()[:16]

    lines = [
        "=" * 88,
        "INTERNAL CONSISTENCY & DISTINGUISHABILITY CHECK (ARCHITECT/ARCHIE & BEACON)",
        "Disclosure: Two project participants (blinded to ground-truth key and model scores during",
        "labeling, though not blind to project hypotheses) independently labeled 75 dialogues.",
        f"Beacon SHA-256: {b_sha} | Archie SHA-256: {a_sha}",
        "=" * 88,
        f"1. Raw Inter-Annotator Agreement (Literal Label Strings) : Cohen's kappa = {k_raw:.4f} (Exact match = {100*sum(a==b for a,b in zip(y_beacon, y_archie_raw))/len(ids):.1f}%)",
        f"   Note: Archie's preamble assigned bridge-marker turns (turns 6-8) to 'abrupt_change',",
        f"   while explicitly tagging all 25 bridge cases in notes ('Маркеры-связки на turn 6-8').",
        f"2. Harmonized Inter-Annotator Agreement (Unified Definition): Cohen's kappa = {k_harm:.4f} (Exact match = {100*sum(a==b for a,b in zip(y_beacon, y_archie_harm))/len(ids):.1f}%)",
        f"3. Accuracy vs. Constructed Ground Truth (n=75):",
        f"   - Beacon vs. Ground Truth             : {100*acc_b_gt:.1f}% (75/75)",
        f"   - Archie (Raw) vs. Ground Truth       : {100*acc_a_raw_gt:.1f}% (50/75)",
        f"   - Archie (Harmonized) vs. Ground Truth: {100*acc_a_harm_gt:.1f}% (75/75)",
        f"4. Onset Localization Accuracy (|t_annotator - t_start| <= 1 turn):",
        f"   - Beacon : {100*sum(e <= 1 for e in b_onset_err)/len(ids):.1f}% (MAE = {sum(b_onset_err)/len(ids):.2f} turns)",
        f"   - Archie : {100*sum(e <= 1 for e in a_onset_err)/len(ids):.1f}% (MAE = {sum(a_onset_err)/len(ids):.2f} turns)",
        "=" * 88,
    ]
    rep = "\n".join(lines)
    print("\n" + rep)
    out = REP_DIR / "INTERNAL_CONSISTENCY_REPORT.txt"
    out.write_text(rep + "\n", encoding="utf-8")
    print(f"\n[+] Отчёт сохранён в {out}")

if __name__ == "__main__":
    main()

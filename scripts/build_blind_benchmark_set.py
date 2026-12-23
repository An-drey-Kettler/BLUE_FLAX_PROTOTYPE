#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import hashlib
import json
from pathlib import Path
import numpy as np

DATA_DIR = Path("data")
ANN_DIR = Path("annotations")
SEED = 20261216

def main():
    rng = np.random.default_rng(SEED)
    pool = json.loads((DATA_DIR / "heldout_raw_pool.json").read_text(encoding="utf-8"))
    print(f"[*] Загружено из пула: {len(pool)} чистых диалогов.")

    # Отбираем диалоги длиной 12..24 реплик для ровной геометрии
    eligible = [d for d in pool if 12 <= len(d["utterances"]) <= 28]
    if len(eligible) < 120:
        eligible = [d for d in pool if len(d["utterances"]) >= 10]
    rng.shuffle(eligible)
    print(f"[*] Отобрано подходящих диалогов: {len(eligible)}")

    # Разбиваем пул на 4 непересекающиеся корзины:
    # 1) Stationary calibration set (для калибровки 5% FPR бюджета)
    # 2) Abrupt changes (резкая смена темы: склейка 2 разных диалогов)
    # 3) Gradual turns (плавный 5-шаговый переход между двумя диалогами)
    # 4) Increased variance (рост дисперсии внутри одной темы без смены темы)
    n_cal = 50
    cal_dials = eligible[:n_cal]
    rest = eligible[n_cal:]

    dataset = []
    # --- 1. Stationary calibration & control ---
    for i, d in enumerate(cal_dials):
        dataset.append({
            "sample_id": f"CAL_{i+1:03d}",
            "split": "calibration",
            "event_type": "stationary",
            "utterances": d["utterances"],
            "t_start": None,
            "t_end": None,
            "source_ids": [d["dialogue_id"]],
        })

    # --- 2. Abrupt changes (30 случаев) ---
    cursor = 0
    for i in range(25):
        if cursor + 1 >= len(rest):
            break
        d1, d2 = rest[cursor], rest[cursor + 1]
        cursor += 2
        cut1 = min(8, len(d1["utterances"]) - 2)
        cut2 = min(8, len(d2["utterances"]))
        utts = d1["utterances"][:cut1] + d2["utterances"][:cut2]
        dataset.append({
            "sample_id": f"EV_ABR_{i+1:03d}",
            "split": "test",
            "event_type": "abrupt_change",
            "utterances": utts,
            "t_start": cut1,
            "t_end": cut1,
            "source_ids": [d1["dialogue_id"], d2["dialogue_id"]],
        })

    # --- 3. Gradual turns (30 случаев: 5-шаговое плавное вплетение новой темы) ---
    for i in range(25):
        if cursor + 1 >= len(rest):
            break
        d1, d2 = rest[cursor], rest[cursor + 1]
        cursor += 2
        u1 = d1["utterances"]
        u2 = d2["utterances"]
        prefix = u1[:6]
        # 5-шаговый переходный мост: постепенное смещение от реплик темы A к репликам темы B
        bridge = [
            f"{u1[6]} By the way, that reminds me of something else.",
            f"Speaking of related things, {u2[0].lower() if u2[0] else ''}",
            f"{u1[7]} Still, {u2[1].lower() if len(u2) > 1 else u2[0].lower()}",
            u2[2] if len(u2) > 2 else u2[0],
            u2[3] if len(u2) > 3 else u2[-1],
        ]
        tail = u2[4:8] if len(u2) > 4 else u2[-2:]
        utts = prefix + bridge + tail
        dataset.append({
            "sample_id": f"EV_GRD_{i+1:03d}",
            "split": "test",
            "event_type": "gradual_turn",
            "utterances": utts,
            "t_start": 6,
            "t_end": 10,
            "source_ids": [d1["dialogue_id"], d2["dialogue_id"]],
        })

    # --- 4. Increased within-topic variance (30 случаев) ---
    for i in range(25):
        if cursor >= len(rest):
            break
        d1 = rest[cursor]
        cursor += 1
        u = d1["utterances"]
        mid = max(6, len(u) // 2)
        first_half = u[:mid]
        # Во второй половине повышаем дисперсию длины/подачи внутри ТОЙ ЖЕ темы (без смены топика)
        second_half = []
        for j, line in enumerate(u[mid:]):
            if j % 2 == 0:
                short_tok = line.split(".")[0].split(",")[0].strip()
                second_half.append(short_tok if len(short_tok) >= 3 else line)
            else:
                second_half.append(f"{line} Honestly, thinking about this exact situation in detail makes every small part stand out even more clearly.")
        utts = first_half + second_half
        dataset.append({
            "sample_id": f"EV_VAR_{i+1:03d}",
            "split": "test",
            "event_type": "increased_variance",
            "utterances": utts,
            "t_start": mid,
            "t_end": len(utts) - 1,
            "source_ids": [d1["dialogue_id"]],
        })

    gt_path = DATA_DIR / "heldout_ground_truth.json"
    gt_bytes = json.dumps(dataset, ensure_ascii=False, indent=2).encode("utf-8")
    gt_path.write_bytes(gt_bytes)
    gt_sha = hashlib.sha256(gt_bytes).hexdigest()

    # Формируем слепой пакет для перекрёстной разметки (без event_type, split и t_start/t_end)
    test_items = [x for x in dataset if x["split"] == "test"]
    perm = rng.permutation(len(test_items))
    blind_pack = []
    key_map = {}
    for blind_idx, orig_idx in enumerate(perm, 1):
        item = test_items[orig_idx]
        b_id = f"BLIND_{blind_idx:03d}"
        blind_pack.append({
            "blind_id": b_id,
            "utterances": [{"turn": t, "text": txt} for t, txt in enumerate(item["utterances"])],
            "annotator_label": "",
            "annotator_onset_turn": None,
            "notes": "",
        })
        key_map[b_id] = item["sample_id"]

    blind_path = ANN_DIR / "blind_review_pack.json"
    blind_bytes = json.dumps(blind_pack, ensure_ascii=False, indent=2).encode("utf-8")
    blind_path.write_bytes(blind_bytes)
    (ANN_DIR / "blind_key_SECRET.json").write_text(json.dumps(key_map, indent=2), encoding="utf-8")

    print(f"[DONE] Ground Truth сохранён: {gt_path} (SHA-256: {gt_sha[:16]}...)")
    print(f"       Всего записей: {len(dataset)} (calibration={len(cal_dials)}, test={len(test_items)})")
    print(f"[DONE] Слепой пакет для разметки: {blind_path} ({len(blind_pack)} диалогов, перемешаны с SEED={SEED})")

if __name__ == "__main__":
    main()

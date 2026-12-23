#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import glob
import hashlib
import json
from pathlib import Path
from datasets import load_dataset

OLD_DIR = Path.home() / "LEGACY" / "DIALOGUE_CORPUS"
OUT_DIR = Path.home() / "LEGACY" / "HELD_OUT_BENCHMARK" / "data"

old_utts = set()
for fp in sorted(glob.glob(str(OLD_DIR / "*.json"))):
    data = json.loads(Path(fp).read_text(encoding="utf-8"))
    for item in data:
        if isinstance(item, dict) and "utterances" in item:
            for u in item["utterances"]:
                old_utts.add(u.strip().lower())
        elif isinstance(item, list):
            for x in item:
                old_utts.add(str(x[0]).strip().lower())

print(f"[*] Загружено {len(old_utts)} уникальных реплик из старого корпуса для контроля утечек.")

# Нативные Parquet-датасеты на HuggingFace (работают в datasets 5.2 без legacy .py скриптов)
candidates = [
    ("benjaminbeilharz/better_daily_dialog", None, "test"),
    ("conv_ai_2", None, "train"),
    ("daily_dialog", "default", "test"),
]

ds = None
used_name = ""
for name, cfg, split in candidates:
    try:
        print(f"[*] Пробуем нативный Parquet {name} ({split})...")
        ds = load_dataset(name, cfg, split=split) if cfg else load_dataset(name, split=split)
        used_name = f"{name}:{split}"
        print(f"[+] Успешно загружен {used_name}: {len(ds)} записей, колонки: {ds.column_names}")
        break
    except Exception as e:
        print(f"[!] {name} недоступен ({type(e).__name__}: {e})")

if ds is None:
    raise RuntimeError("Не удалось загрузить ни один кандидат.")

# Собираем диалоги (если в better_daily_dialog реплики идут по строкам с dialog_id, группируем по dialog_id)
pool = []
overlap_dropped = 0

if "dialog_id" in ds.column_names and "utterance" in ds.column_names:
    grouped = {}
    for row in ds:
        did = str(row["dialog_id"])
        grouped.setdefault(did, []).append(str(row["utterance"]).strip())
    for did, utts in grouped.items():
        utts = [u for u in utts if u]
        if len(utts) < 10:
            continue
        if any(u.lower() in old_utts for u in utts[:4]):
            overlap_dropped += 1
            continue
        pool.append({"dialogue_id": f"dd_{did}", "source": used_name, "utterances": utts})
else:
    for idx, row in enumerate(ds):
        utts = []
        for col in ["dialog", "utterances", "turns"]:
            if col in row and isinstance(row[col], list):
                utts = [str(x).strip() for x in row[col] if str(x).strip()]
                break
        if len(utts) < 10:
            continue
        if any(u.lower() in old_utts for u in utts[:4]):
            overlap_dropped += 1
            continue
        pool.append({"dialogue_id": f"ho_{idx}", "source": used_name, "utterances": utts})

out_file = OUT_DIR / "heldout_raw_pool.json"
raw_bytes = json.dumps(pool, ensure_ascii=False, indent=2).encode("utf-8")
out_file.write_bytes(raw_bytes)
sha = hashlib.sha256(raw_bytes).hexdigest()

manifest = {
    "source": used_name,
    "total_clean_dialogues": len(pool),
    "overlap_dropped": overlap_dropped,
    "file": str(out_file),
    "sha256": sha,
}
(OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"\n[DONE] Сохранено {len(pool)} чистых held-out диалогов (отсеяно пересечений: {overlap_dropped}).")
print(f"[DONE] SHA-256: {sha[:16]}... -> {out_file}")

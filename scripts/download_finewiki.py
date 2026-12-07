import json
import re
from datasets import load_dataset

print("Подключаюсь к Hugging Face...")
dataset = load_dataset("HuggingFaceFW/finewiki", name="en", split="train", streaming=True)

max_bytes = 1 * 1024 * 1024 * 1024  # Лимит 1 ГБ
current_bytes = 0
articles_count = 0

def split_by_main_chapters(text):
    parts = re.split(r'\n(?=## )', text.strip())
    chapters = []
    
    for part in parts:
        lines = part.split('\n', 1)
        header = lines[0].strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        
        if header.startswith('# '):
            chapters.append({"chapter": "Introduction", "content": body})
        elif header.startswith('## '):
            chapters.append({"chapter": header[3:].strip(), "content": body})
            
    return chapters

print("Начинаю скачивание и нарезку...")
with open("finewiki_en_chapters_1gb.jsonl", "w", encoding="utf-8") as f:
    for row in dataset:
        record = {
            "title": row["title"],
            "chapters": split_by_main_chapters(row["text"])
        }
        
        line = json.dumps(record, ensure_ascii=False) + "\n"
        line_bytes = len(line.encode("utf-8"))
        
        if current_bytes + line_bytes > max_bytes:
            break
            
        f.write(line)
        current_bytes += line_bytes
        articles_count += 1
        
        if articles_count % 5000 == 0:
            print(f"Скачано статей: {articles_count} ({current_bytes / (1024**2):.1f} МБ)")

print(f"Готово! Всего статей: {articles_count}, размер: {current_bytes / (1024**2):.2f} МБ")

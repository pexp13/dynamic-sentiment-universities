"""Собирает Colab-ноутбук для разметки тона сегментов корпуса связкой двух моделей.

Модели: seara/rubert-base-cased-russian-sentiment и blanchefort/rubert-base-cased-sentiment-rurewiews
(лучшие на эталоне УрФУ, см. colab/tone_model_results.csv).

Выход (папка colab/):
  corpus_segments.jsonl.gz      — уникальные сегменты корпуса: {key, text, methods}; key = sentiment.key_of(text);
  tone_corpus_colab.ipynb       — ноутбук: считает вероятности neg/neu/pos обеих моделей, пишет
                                  tone_corpus_probs.csv.gz (key + 6 столбцов); возобновляется с места остановки
                                  (результаты пишутся на Google Диск, если он подключён).
Дальше локально: python apply_tone.py — калибровка на эталоне и тон −2…+2 для корпуса.
Запуск: python build_corpus_colab.py

Режим --v3: те же модели для сегментов облачной разметки v3 (data/segments_v3cloud.jsonl, проверка устойчивости):
  v3_segments.jsonl.gz + tone_v3_colab.ipynb → tone_v3_probs.csv.gz;
  дальше python apply_tone.py colab/tone_v3_probs.csv.gz data/sent_ens_v3.jsonl
"""
import gzip
import json
import sys

from sentiment import key_of
from vkapi import HERE

OUT = HERE / "colab"
METHOD_ORDER = ["v4", "v1", "v5", "v2"]  # v4 — основной сегментатор, размечается первым

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                  "source": src.strip("\n").splitlines(keepends=True)})


md("""
# Тон сегментов корпуса: seara rubert-base + blanchefort rurewiews

Считает вероятности негатив / нейтрал / позитив двух моделей для всех уникальных сегментов корпуса.
Калибровка в шкалу −2…+2 делается потом локально (`apply_tone.py`) по эталону УрФУ.

**Как запустить**
1. Среда выполнения → Сменить среду выполнения → **GPU (T4)**.
2. «Выполнить всё». Разрешите доступ к Google Диску — туда пишутся результаты, чтобы при обрыве сессии
   продолжить с того же места. Без Диска результаты пишутся в /content (при обрыве пропадут).
3. В первой ячейке загрузите `corpus_segments.jsonl.gz`, если его ещё нет на Диске в папке `tone_corpus`.
4. В конце скачается `tone_corpus_probs.csv.gz` — положите его в `article-research/colab/`.

`METHODS` задаёт, сегменты каких сегментаторов размечать: сначала `["v4"]` (основной, ~75 тыс.),
потом можно добавить `"v1", "v5", "v2"` и перезапустить — уже размеченное пропустится.
""")

code("""
import os, gzip, json, time, shutil
METHODS = ["v4"]          # затем: ["v4", "v1", "v5", "v2"]
MODELS = {"seara": "seara/rubert-base-cased-russian-sentiment",
          "rurewiews": "blanchefort/rubert-base-cased-sentiment-rurewiews"}

try:
    from google.colab import drive, files
    drive.mount("/content/drive")
    WORK = "/content/drive/MyDrive/tone_corpus"
except Exception as e:
    print("Диск не подключён:", e)
    files = None
    WORK = "/content/tone_corpus"
os.makedirs(WORK, exist_ok=True)
SRC = f"{WORK}/corpus_segments.jsonl.gz"
if not os.path.exists(SRC):
    if os.path.exists("corpus_segments.jsonl.gz"):
        shutil.move("corpus_segments.jsonl.gz", SRC)
    elif files:
        up = files.upload()
        shutil.move(next(iter(up)), SRC)
segs = [json.loads(l) for l in gzip.open(SRC, "rt", encoding="utf-8")]
todo_all = [s for s in segs if set(s["methods"]) & set(METHODS)]
print(f"всего уникальных сегментов {len(segs)}, к разметке по {METHODS}: {len(todo_all)}")
""")

code("""
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
device = "cuda" if torch.cuda.is_available() else "cpu"
print("устройство:", device)

def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    if device == "cuda":
        model = model.half()
    labels = {i: str(l).lower() for i, l in model.config.id2label.items()}
    pick = [next(i for i, l in labels.items() if l.startswith(k)) for k in ("neg", "neu", "pos")]
    return tok, model, pick

OUT = {short: f"{WORK}/probs_{short}.csv" for short in MODELS}

def done_keys(path):
    if not os.path.exists(path):
        return set()
    return {line.split(",", 1)[0] for line in open(path, encoding="utf-8")}

BS, CHUNK = 64, 4096
for short, name in MODELS.items():
    have = done_keys(OUT[short])
    todo = [s for s in todo_all if s["key"] not in have]
    print(f"→ {short}: готово {len(have)}, осталось {len(todo)}", flush=True)
    if not todo:
        continue
    tok, model, pick = load(name)
    todo.sort(key=lambda s: len(s["text"]))
    t0 = time.time()
    with open(OUT[short], "a", encoding="utf-8") as f, torch.no_grad():
        for c in range(0, len(todo), CHUNK):
            chunk = todo[c:c + CHUNK]
            rows = []
            for i in range(0, len(chunk), BS):
                b = chunk[i:i + BS]
                enc = tok([s["text"] for s in b], padding=True, truncation=True, max_length=512,
                          return_tensors="pt").to(device)
                p = model(**enc).logits.float().softmax(-1)[:, pick].cpu().numpy()
                p = p / p.sum(1, keepdims=True)
                rows += [f"{s['key']},{a:.4f},{n:.4f},{q:.4f}\\n" for s, (a, n, q) in zip(b, p)]
            f.writelines(rows); f.flush()
            k = c + len(chunk)
            print(f"   {k}/{len(todo)}, {k / (time.time() - t0):.0f} сегм/с", flush=True)
    del model; torch.cuda.empty_cache()
""")

code("""
import pandas as pd
parts = []
for short in MODELS:
    d = pd.read_csv(OUT[short], header=None, names=["key", f"{short}:neg", f"{short}:neu", f"{short}:pos"])
    parts.append(d.drop_duplicates("key").set_index("key"))
res = parts[0].join(parts[1], how="inner").reset_index()
res = res[res.key.isin({s["key"] for s in todo_all})]
res.to_csv(f"{WORK}/tone_corpus_probs.csv.gz", index=False, compression="gzip")
print(len(res), "сегментов с вероятностями обеих моделей →", f"{WORK}/tone_corpus_probs.csv.gz")
if files:
    files.download(f"{WORK}/tone_corpus_probs.csv.gz")
""")


def main_v3():
    """Сегменты v3 → v3_segments.jsonl.gz и копия ноутбука с METHODS = ["v3"] и своими именами файлов."""
    texts = {}
    for line in open(HERE / "data" / "segments_v3cloud.jsonl", encoding="utf-8"):
        for s in json.loads(line)["segments"]:
            texts[key_of(s["text"])] = s["text"]
    with gzip.open(OUT / "v3_segments.jsonl.gz", "wt", encoding="utf-8") as f:
        for k, t in texts.items():
            f.write(json.dumps({"key": k, "text": t, "methods": ["v3"]}, ensure_ascii=False) + "\n")
    nb = json.dumps({"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                                  "kernelspec": {"name": "python3", "display_name": "Python 3"}},
                     "nbformat": 4, "nbformat_minor": 0}, ensure_ascii=False, indent=1)
    for a, b in [("corpus_segments.jsonl.gz", "v3_segments.jsonl.gz"), ("tone_corpus_probs.csv.gz", "tone_v3_probs.csv.gz"),
                 ('METHODS = [\\"v4\\"]          # затем: [\\"v4\\", \\"v1\\", \\"v5\\", \\"v2\\"]', 'METHODS = [\\"v3\\"]'),
                 ("корпуса: seara", "разметки v3: seara")]:
        assert a in nb, a
        nb = nb.replace(a, b)
    (OUT / "tone_v3_colab.ipynb").write_text(nb, encoding="utf-8")
    print(f"сегментов v3 {len(texts)} → v3_segments.jsonl.gz; ноутбук tone_v3_colab.ipynb")


def main():
    if "--v3" in sys.argv:
        return main_v3()
    OUT.mkdir(exist_ok=True)
    methods = {}
    texts = {}
    for line in open(HERE / "data" / "segments.jsonl", encoding="utf-8"):
        d = json.loads(line)
        for s in d["segments"]:
            k = key_of(s["text"])
            texts[k] = s["text"]
            methods.setdefault(k, set()).add(d["method"])
    order = sorted(texts, key=lambda k: min(METHOD_ORDER.index(m) for m in methods[k]))
    with gzip.open(OUT / "corpus_segments.jsonl.gz", "wt", encoding="utf-8") as f:
        for k in order:
            f.write(json.dumps({"key": k, "text": texts[k], "methods": sorted(methods[k])}, ensure_ascii=False) + "\n")
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    (OUT / "tone_corpus_colab.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    size = (OUT / "corpus_segments.jsonl.gz").stat().st_size / 1e6
    n_v4 = sum("v4" in m for m in methods.values())
    print(f"сегментов {len(texts)} (v4: {n_v4}), corpus_segments.jsonl.gz {size:.1f} МБ; ноутбук tone_corpus_colab.ipynb")


if __name__ == "__main__":
    main()

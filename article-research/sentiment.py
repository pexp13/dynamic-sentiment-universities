"""Тональность сегментов двумя моделями.

- rubert — seara/rubert-tiny2-russian-sentiment (нейросеть, neutral / positive / negative);
- nlpjs  — словарный nlp.js 4.26.1 (AFINN_ru со стеммингом), метка по знаку score —
  тот же анализатор, что в ../sentiment-compare.

Тексты сегментов дедуплицируются (один и тот же фрагмент встречается в нескольких
методах сегментации) и кэшируются по хэшу: при перезапуске уже размеченное не считается.
Порядок — сначала v4 (основной метод), потом v1, v5, v2.

Вход:  data/segments.jsonl
Выход: data/sent_rubert.jsonl, data/sent_nlpjs.jsonl — {key, ...}; key = sha1(текст)[:16]
Запуск: python sentiment.py [--only rubert|nlpjs] [--threads 4]
"""
import argparse
import hashlib
import json
import subprocess
import time

from vkapi import HERE

ORDER = ["v4", "v1", "v5", "v2"]
RUBERT = "seara/rubert-tiny2-russian-sentiment"
BATCH = 64


def key_of(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def unique_texts():
    """{key: text} в порядке ORDER (dict сохраняет порядок вставки)."""
    by_method = {m: [] for m in ORDER}
    for line in open(HERE / "data" / "segments.jsonl", encoding="utf-8"):
        d = json.loads(line)
        by_method[d["method"]].extend(s["text"] for s in d["segments"])
    texts = {}
    for m in ORDER:
        for t in by_method[m]:
            texts.setdefault(key_of(t), t)
    return texts


def done_keys(path):
    if not path.exists():
        return set()
    return {json.loads(line)["key"] for line in open(path, encoding="utf-8") if line.strip()}


def run_rubert(texts, threads):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = HERE / "data" / "sent_rubert.jsonl"
    todo = [(k, t) for k, t in texts.items() if k not in done_keys(path)]
    print(f"rubert: к разметке {len(todo)} из {len(texts)}", flush=True)
    if not todo:
        return
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(RUBERT)
    model = AutoModelForSequenceClassification.from_pretrained(RUBERT).eval()
    labels = model.config.id2label

    start = time.time()
    with open(path, "a", encoding="utf-8") as out, torch.no_grad():
        # кусками по 5000, внутри куска сортировка по длине — меньше паддинга
        for c in range(0, len(todo), 5000):
            chunk = sorted(todo[c:c + 5000], key=lambda kt: len(kt[1]))
            for i in range(0, len(chunk), BATCH):
                batch = chunk[i:i + BATCH]
                enc = tok([t for _, t in batch], padding=True, truncation=True,
                          max_length=512, return_tensors="pt")
                probs = model(**enc).logits.softmax(-1).tolist()
                for (k, _), p in zip(batch, probs):
                    rec = {labels[j]: round(x, 4) for j, x in enumerate(p)}
                    rec["label"] = max(rec, key=rec.get)
                    rec["key"] = k
                    out.write(json.dumps(rec) + "\n")
            out.flush()
            done = min(c + 5000, len(todo))
            rate = done / (time.time() - start)
            print(f"  rubert {done}/{len(todo)}, {rate:.0f}/с, осталось ~{(len(todo) - done) / rate / 60:.0f} мин",
                  flush=True)


def run_nlpjs(texts):
    path = HERE / "data" / "sent_nlpjs.jsonl"
    todo = [(k, t) for k, t in texts.items() if k not in done_keys(path)]
    print(f"nlpjs: к разметке {len(todo)} из {len(texts)}", flush=True)
    if not todo:
        return
    # ensure_ascii: иначе экзотические разделители строк в тексте рвут JSONL на стороне Node
    payload = "".join(json.dumps({"key": k, "text": t}) + "\n" for k, t in todo)
    res = subprocess.run(["node", str(HERE / "nlpjs_batch.js")], input=payload.encode("utf-8"),
                         capture_output=True, check=True)
    with open(path, "a", encoding="utf-8") as out:
        for line in res.stdout.decode("utf-8").splitlines():
            r = json.loads(line)
            r["label"] = r.pop("vote")
            out.write(json.dumps(r) + "\n")
    print("  nlpjs готово", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["rubert", "nlpjs"])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    texts = unique_texts()
    print(f"Уникальных сегментов: {len(texts)}", flush=True)
    if args.only != "rubert":
        run_nlpjs(texts)
    if args.only != "nlpjs":
        run_rubert(texts, args.threads)


if __name__ == "__main__":
    main()

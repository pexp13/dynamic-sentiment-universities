"""v3 — LLM-сегментатор через OpenRouter: границы сегментов, объект оценки и тон −2…+2 / смешанный.

Инструкция модели — v3_instructions.md (та же процедура, что предразметка эталона УрФУ).
Текст подаётся пронумерованными предложениями (razdel внутри абзацев, как в разметчике);
модель возвращает начала сегментов: номер предложения или "номер:фраза" для границы внутри.

Режимы:
  --pilot N    первые N отзывов эталона УрФУ (по умолчанию — только отмеченные «готово»
               в annotator_backup.json, если он есть) → ../segments/segments_v3api.csv,
               дальше `python compare_segments.py` сравнит их с ручной разметкой;
  --corpus     «Табитуриент» + посты ВК со статусом → data/segments_v3.jsonl
               (формат data/segments.jsonl, method = "v3", плюс tone и object у сегмента);
  --dry-run    ничего не отправлять: показать первый запрос и оценку объёма;
  --list-models  модели в каталоге OpenRouter с ценами (по умолчанию Anthropic;
               --filter ':free' — бесплатные).

Ключ: OPENROUTER_API_KEY в .env. Модель: --model (идентификатор из --list-models).
Возобновляемо: уже размеченные id пропускаются. Расход токенов и стоимость — в data/v3_usage.jsonl.
Запуск: python segment_llm.py --pilot 20 --model <id>
"""
import argparse
import csv
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from razdel import sentenize

from vkapi import HERE, load_env

ROOT = HERE.parent
API = "https://openrouter.ai/api/v1"
INSTRUCTIONS = (HERE / "v3_instructions.md").read_text(encoding="utf-8")
PAR_RE = re.compile(r"\n\s*\n")
TONES = {-2: "neg2", -1: "neg1", 0: "neu", 1: "pos1", 2: "pos2", "m": "mixed"}
USAGE = HERE / "data" / "v3_usage.jsonl"
_lock = threading.Lock()


def units_of(text):
    """[(start, end, начало_абзаца)] — предложения razdel внутри абзацев, как в разметчике."""
    units, pos, paragraphs = [], 0, []
    for m in PAR_RE.finditer(text):
        paragraphs.append((pos, m.start()))
        pos = m.end()
    paragraphs.append((pos, len(text)))
    for pstart, pend in paragraphs:
        first = True
        for s in sentenize(text[pstart:pend]):
            if s.text.strip():
                units.append((pstart + s.start, pstart + s.stop, first))
                first = False
    return units


def numbered(text, units):
    return "\n".join(f"{i}{'¶' if par else ''} {text[s:e]}" for i, (s, e, par) in enumerate(units))


def parse_answer(raw, text, units):
    """Ответ модели → [(смещение, тон, объект)]; ValueError, если ответ не по формату."""
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("нет JSON в ответе")
    segs = json.loads(m.group(0))["segments"]
    out = []
    for seg in segs:
        start, tone = seg["start"], seg["tone"]
        if isinstance(start, str) and ":" in start:
            u, phrase = start.split(":", 1)
            s, e, _ = units[int(u)]
            k = text[s:e].find(phrase.strip())
            if k <= 0:  # фраза не найдена или совпала с началом предложения — граница по предложению
                off = s
            else:
                off = s + k
        else:
            off = units[int(start)][0]
        if tone not in TONES:
            tone = int(tone) if str(tone).lstrip("-").isdigit() else "m"
        out.append((off, TONES.get(tone, "mixed"), str(seg.get("object", "")).strip()))
    out.sort()
    if not out or out[0][0] != units[0][0]:
        out.insert(0, (units[0][0], out[0][1] if out else "neu", out[0][2] if out else ""))
    dedup = []
    for o in out:
        if not dedup or o[0] > dedup[-1][0]:
            dedup.append(o)
    return dedup


def ask(key, model, text, units, retries=3):
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": numbered(text, units)},
        ],
        "max_tokens": 8000,
        "usage": {"include": True},
    }
    for attempt in range(retries):
        try:
            r = requests.post(f"{API}/chat/completions", json=body, timeout=300,
                              headers={"Authorization": f"Bearer {key}"})
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            d = r.json()
            raw = d["choices"][0]["message"]["content"] or ""
            return raw, d.get("usage", {})
        except (requests.RequestException, KeyError, ValueError) as e:
            if attempt == retries - 1:
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("исчерпаны попытки")


def label_doc(key, model, doc_id, text):
    units = units_of(text)
    if not units:
        return None
    last_err = None
    for _ in range(2):  # второй шанс, если ответ не разобрался
        raw, usage = ask(key, model, text, units)
        with _lock, open(USAGE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": doc_id, "model": model, **usage}) + "\n")
        try:
            return parse_answer(raw, text, units)
        except (ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
            last_err = e
    print(f"  {doc_id}: ответ не разобран ({last_err}), пропуск", flush=True)
    return None


def segments_of(text, offs):
    ends = [o for o, _, _ in offs[1:]] + [len(text)]
    return [(text[s:e].strip(), tone, obj) for (s, tone, obj), e in zip(offs, ends) if text[s:e].strip()]


# ---------- данные

def pilot_docs(n):
    texts = {r["id"]: r for r in csv.DictReader(
        open(ROOT / "tabiturient_parser" / "urfu_reviews.csv", encoding="utf-8-sig"))}
    ids = list(texts)
    backup = HERE / "annotator_backup.json"
    if backup.exists():
        done = [rid for rid, s in json.load(open(backup, encoding="utf-8")).items() if s.get("done")]
        if done:
            ids = [rid for rid in ids if rid in done]
            print(f"пилот: берутся отзывы, отмеченные «готово» ({len(ids)})")
    return [(rid, texts[rid]["text"], texts[rid]["sentiment"]) for rid in ids[:n]]


def corpus_docs():
    for line in open(HERE / "data" / "tabiturient_clean.jsonl", encoding="utf-8"):
        d = json.loads(line)
        yield d["id"], d["text"], d["source"]
    for line in open(HERE / "data" / "vk_labeled.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d.get("status"):
            yield d["id"], d["text"], d["source"]


def run(docs, key, model, workers, write):
    def one(doc):
        doc_id, text, extra = doc
        offs = label_doc(key, model, doc_id, text)
        if offs:
            with _lock:
                write(doc_id, text, extra, offs)
        return doc_id
    t0, n = time.time(), 0
    with ThreadPoolExecutor(workers) as ex:
        for _ in ex.map(one, docs):
            n += 1
            if n % 25 == 0:
                print(f"  {n}/{len(docs)}, {n / (time.time() - t0) * 60:.0f} текстов/мин", flush=True)


def list_models(filt):
    for m in requests.get(f"{API}/models", timeout=60).json()["data"]:
        if filt in m["id"]:
            p = m.get("pricing", {})
            print(f"{m['id']:45} вход ${float(p.get('prompt', 0)) * 1e6:.2f}  выход ${float(p.get('completion', 0)) * 1e6:.2f} за 1M")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", type=int)
    g.add_argument("--corpus", action="store_true")
    g.add_argument("--list-models", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--filter", default="anthropic/", help="подстрока id для --list-models, напр. ':free'")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.list_models:
        return list_models(a.filter)

    if a.pilot:
        docs = pilot_docs(a.pilot)
        out_path = ROOT / "segments" / "segments_v3api.csv"
    else:
        docs = list(corpus_docs())
        out_path = HERE / "data" / "segments_v3.jsonl"

    if a.dry_run:
        chars = sum(len(t) for _, t, _ in docs)
        print(f"текстов {len(docs)}, знаков {chars:,}, ≈ {chars / 3.5 / 1e6:.2f}–{chars / 2.5 / 1e6:.2f} млн токенов текста"
              f" + инструкция ≈ {len(INSTRUCTIONS) / 2.5 / 1e3:.1f} тыс. токенов на запрос")
        _, text, _ = docs[0]
        print("\n--- первый запрос (user) ---\n" + numbered(text, units_of(text))[:1500])
        return

    if not a.model:
        sys.exit("укажи --model (список: python segment_llm.py --list-models)")
    key = load_env().get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("нет OPENROUTER_API_KEY в .env")

    if a.pilot:
        done = set()
        if out_path.exists():
            done = {r["review_id"] for r in csv.DictReader(open(out_path, encoding="utf-8-sig"))}
        new = not out_path.exists()
        f = open(out_path, "a", encoding="utf-8-sig" if new else "utf-8", newline="")
        w = csv.writer(f)
        if new:
            w.writerow(["review_id", "sentiment_doc", "seg_num", "object", "tone", "seg_len", "seg_text"])

        def write(doc_id, text, sentiment, offs):
            for k, (t, tone, obj) in enumerate(segments_of(text, offs), 1):
                w.writerow([doc_id, sentiment, k, obj, tone, len(t), t])
            f.flush()
    else:
        sys.path.insert(0, str(HERE))
        from segment import theme_of
        done = set()
        if out_path.exists():
            done = {json.loads(l)["doc_id"] for l in open(out_path, encoding="utf-8")}
        f = open(out_path, "a", encoding="utf-8")

        def write(doc_id, text, source, offs):
            segs = [{"i": i, "text": t, "theme": theme_of(t), "tone": tone, "object": obj}
                    for i, (t, tone, obj) in enumerate(segments_of(text, offs))]
            f.write(json.dumps({"doc_id": doc_id, "source": source, "method": "v3", "segments": segs},
                               ensure_ascii=False) + "\n")
            f.flush()

    todo = [d for d in docs if d[0] not in done]
    print(f"к разметке {len(todo)} из {len(docs)}, модель {a.model}", flush=True)
    run(todo, key, a.model, a.workers, write)
    f.close()
    cost = sum(json.loads(l).get("cost", 0) or 0 for l in open(USAGE, encoding="utf-8")) if USAGE.exists() else 0
    print(f"готово → {out_path}; всего потрачено по журналу: ${cost:.2f}")


if __name__ == "__main__":
    main()

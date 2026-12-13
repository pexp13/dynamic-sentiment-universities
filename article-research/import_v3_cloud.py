"""Забирает разметку v3 из облачной сессии (cloud_v3/out/*.jsonl) в формат проекта.

Пилот (out/pilot_*.jsonl, отзывы эталона УрФУ) → ../segments/segments_v3api.csv — дальше
`python compare_segments.py pre` покажет строку «v3 API» (границы, тон, полная шкала).
Выборка (out/sample_*.jsonl) → data/segments_v3cloud.jsonl — формат data/segments.jsonl
({doc_id, source, method: "v3", segments: [{i, text, theme, tone, object}]}), тон уже −2…+2.
Начала сегментов переводятся в смещения по тем же предложениям, что во входе сессии (segment_llm.units_of).
Запуск: python import_v3_cloud.py
"""
import csv
import json

from segment import theme_of
from segment_llm import units_of
from vkapi import HERE

ROOT = HERE.parent
CLOUD = HERE / "cloud_v3" / "out"
TONE = {-2: "neg2", -1: "neg1", 0: "neu", 1: "pos1", 2: "pos2", "m": "mixed"}
TONE_NUM = {-2: -2, -1: -1, 0: 0, 1: 1, 2: 2, "m": None}


def offsets(text, s):
    U = units_of(text)
    out = []
    for start, tone, obj in s:
        if isinstance(start, str):
            u, phrase = start.split(":", 1)
            a, b, _ = U[int(u)]
            k = text[a:b].find(phrase.strip())
            off = a + k if k > 0 else a
        else:
            off = U[int(start)][0]
        out.append((off, tone, obj))
    out.sort(key=lambda t: t[0])
    ded = [o for i, o in enumerate(out) if i == 0 or o[0] > out[i - 1][0]]
    ends = [o[0] for o in ded[1:]] + [len(text)]
    return [(text[o:e].strip(), tone, obj) for (o, tone, obj), e in zip(ded, ends) if text[o:e].strip()]


def main():
    urfu = {r["id"]: r for r in csv.DictReader(open(ROOT / "tabiturient_parser" / "urfu_reviews.csv", encoding="utf-8-sig"))}
    pilot = [json.loads(l) for f in sorted(CLOUD.glob("pilot_*.jsonl")) for l in open(f, encoding="utf-8") if l.strip()]
    if pilot:
        path = ROOT / "segments" / "segments_v3api.csv"
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["review_id", "sentiment_doc", "seg_num", "object", "tone", "seg_len", "seg_text"])
            for r in pilot:
                rv = urfu[r["id"]]
                for k, (t, tone, obj) in enumerate(offsets(rv["text"], r["s"]), 1):
                    w.writerow([r["id"], rv["sentiment"], k, obj, TONE[tone], len(t), t])
        print(f"пилот: {len(pilot)} отзывов → {path}; дальше: python compare_segments.py pre")

    sample = [json.loads(l) for f in sorted(CLOUD.glob("sample_*.jsonl")) for l in open(f, encoding="utf-8") if l.strip()]
    if sample:
        tab = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(HERE / "data" / "tabiturient_clean.jsonl", encoding="utf-8")}
        path = HERE / "data" / "segments_v3cloud.jsonl"
        n = 0
        with open(path, "w", encoding="utf-8") as f:
            for r in sample:
                segs = offsets(tab[r["id"]], r["s"])
                n += len(segs)
                f.write(json.dumps({"doc_id": r["id"], "source": "tabiturient", "method": "v3", "segments": [
                    {"i": i, "text": t, "theme": theme_of(t), "tone": TONE_NUM[tone], "mixed": tone == "m", "object": obj}
                    for i, (t, tone, obj) in enumerate(segs)]}, ensure_ascii=False) + "\n")
        print(f"выборка: {len(sample)} отзывов, {n} сегментов → {path}")
    if not pilot and not sample:
        print("в cloud_v3/out нет результатов")


if __name__ == "__main__":
    main()

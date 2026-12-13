# -*- coding: utf-8 -*-
"""Варианты сегментации 1 (абзацы) и 2 (razdel, предложения) для urfu_reviews.csv."""
import csv
import re
from razdel import sentenize

SRC = "../tabiturient_parser/urfu_reviews.csv"


def load_reviews():
    with open(SRC, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def paragraphs(text):
    """Сегменты-абзацы: делим по пустым строкам, как есть в тексте."""
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def sentences(text):
    return [s.text.strip() for s in sentenize(text) if s.text.strip()]


def write_segments(path, rows, splitter):
    n_total = 0
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "sentiment_doc", "seg_num", "seg_len", "seg_text"])
        for r in rows:
            segs = splitter(r["text"])
            for i, s in enumerate(segs, 1):
                w.writerow([r["id"], r["sentiment"], i, len(s), s])
            n_total += len(segs)
    return n_total


if __name__ == "__main__":
    rows = load_reviews()
    n1 = write_segments("segments_v1_paragraphs.csv", rows, paragraphs)
    n2 = write_segments("segments_v2_razdel.csv", rows, sentences)
    print(f"reviews: {len(rows)}")
    print(f"v1 paragraphs: {n1} segments, avg {n1/len(rows):.1f} per review")
    print(f"v2 razdel sentences: {n2} segments, avg {n2/len(rows):.1f} per review")
    # выборка для варианта 3: стратифицируем по тональности и длине
    import statistics
    for r in rows:
        r["len"] = len(r["text"])
    print("\nкандидаты для LLM-выборки (id, sentiment, chars, paragraphs):")
    by_sent = {}
    for r in rows:
        by_sent.setdefault(r["sentiment"], []).append(r)
    for snt, group in by_sent.items():
        group.sort(key=lambda r: r["len"])
        # короткий, медианный, длинный
        picks = [group[0], group[len(group) // 2], group[-1]]
        for p in picks:
            print(f"  {p['id']}\t{snt}\t{p['len']}\t{len(paragraphs(p['text']))}")

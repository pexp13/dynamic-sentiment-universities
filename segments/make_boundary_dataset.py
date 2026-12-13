# -*- coding: utf-8 -*-
"""Готовит boundary_dataset.csv для классификатора границ (Lukasik-style).

Кандидат = стык двух соседних предложений (razdel). Метка 1, если стык
совпадает с началом тонального сегмента В3. Контекст — до 3 предложений
слева и справа от стыка.
"""
import csv

CTX = 3  # предложений с каждой стороны


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def offsets(text, seg_texts):
    out, pos = [], 0
    for s in seg_texts:
        i = text.find(s, pos)
        if i == -1:
            i = text.find(s)
        out.append((i, i + len(s)))
        pos = i + len(s)
    return out


reviews = {r["id"]: r["text"] for r in load("../tabiturient_parser/urfu_reviews.csv")}

sents_by_rev, gold_by_rev = {}, {}
by_rev = {}
for r in load("segments_v2_razdel.csv"):
    by_rev.setdefault(r["review_id"], []).append(r["seg_text"])
for rid, texts in by_rev.items():
    sents_by_rev[rid] = list(zip(texts, offsets(reviews[rid], texts)))

by_rev3 = {}
for r in load("segments_v3_llm.csv"):
    by_rev3.setdefault(r["review_id"], []).append(r["seg_text"])
n_gold_total = 0
for rid, texts in by_rev3.items():
    offs = offsets(reviews[rid], texts)
    gold_by_rev[rid] = {s for s, e in offs[1:]}  # внутренние границы
    n_gold_total += len(offs) - 1

rows, n_pos = [], 0
for rid, sents in sents_by_rev.items():
    gold = gold_by_rev[rid]
    for i in range(len(sents) - 1):
        gap_pos = sents[i + 1][1][0]  # начало правого предложения
        label = 1 if gap_pos in gold else 0
        n_pos += label
        left = " ".join(t for t, _ in sents[max(0, i - CTX + 1):i + 1])
        right = " ".join(t for t, _ in sents[i + 1:i + 1 + CTX])
        rows.append([rid, gap_pos, label, left, right])

with open("boundary_dataset.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["review_id", "gap_pos", "label", "left", "right"])
    w.writerows(rows)

print(f"gaps: {len(rows)}, positives: {n_pos} ({100*n_pos/len(rows):.1f}%)")
print(f"gold boundaries total: {n_gold_total}, "
      f"ceiling recall: {100*n_pos/n_gold_total:.1f}%")

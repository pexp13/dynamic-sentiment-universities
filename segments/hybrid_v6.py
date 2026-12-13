# -*- coding: utf-8 -*-
"""В6 — гибрид: вероятности cross-segment ruBert-base + абзацный приор.

Правило с двумя порогами: граница, если (стык совпадает с границей абзаца и
prob >= t_para) или (не совпадает и prob >= t_text). Пороги подбираются на
train-фолдах той же групповой 7-фолдовой кросс-валидации по отзывам, что и в
Colab; вероятности BERT — out-of-fold. Выход: метрики + segments_v6_crossseg.csv.
"""
import csv
from itertools import product

from sklearn.model_selection import GroupKFold

N_GOLD_TOTAL = 690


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


reviews = {r["id"]: r for r in load("../tabiturient_parser/urfu_reviews.csv")}

# границы абзацев (внутренние старты В1)
para_starts = {}
by_rev = {}
for r in load("segments_v1_paragraphs.csv"):
    by_rev.setdefault(r["review_id"], []).append(r["seg_text"])
for rid, texts in by_rev.items():
    offs = offsets(reviews[rid]["text"], texts)
    para_starts[rid] = {s for s, e in offs[1:]}

preds = load("boundary_predictions_ruBert-base.csv")
for p in preds:
    p["prob"] = float(p["prob"])
    p["label"] = int(p["label"])
    p["gap_pos"] = int(p["gap_pos"])
    p["is_para"] = p["gap_pos"] in para_starts[p["review_id"]]

n_para_gaps = sum(p["is_para"] for p in preds)
n_para_all = sum(len(v) for v in para_starts.values())
print(f"абзацных границ: {n_para_all}, из них на стыках предложений: {n_para_gaps}")

def metrics(sel, n_gold_total=None):
    tp = sum(1 for p in sel if p["label"] == 1 and p["hyb"] == 1)
    n_pred = sum(1 for p in sel if p["hyb"] == 1)
    n_gold = sum(1 for p in sel if p["label"] == 1)
    P = tp / n_pred if n_pred else 0.0
    R = tp / n_gold if n_gold else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    out = {"P": P, "R": R, "F1": F, "tp": tp, "n_pred": n_pred}
    if n_gold_total:
        Rf = tp / n_gold_total
        out["R_full"] = Rf
        out["F1_full"] = 2 * P * Rf / (P + Rf) if P + Rf else 0.0
    return out


def apply_rule(items, t_para, t_text):
    for p in items:
        thr = t_para if p["is_para"] else t_text
        p["hyb"] = 1 if p["prob"] >= thr else 0


# все абзацные границы (включая не лежащие на стыках предложений) входят в В6
# всегда; из прошлого прогона правило само выучило t_para=0.00 на всех фолдах.
# Кандидаты BERT — только стыки вне абзацных границ; тюним единственный порог.
GRID = [i / 100 for i in range(101)]
groups = [p["review_id"] for p in preds]
gkf = GroupKFold(n_splits=7)
idx = list(range(len(preds)))

# gold-границы В3, совпадающие с границами абзацев (по всем отзывам)
gold_by_rev = {}
by_rev3 = {}
for r in load("segments_v3_llm.csv"):
    by_rev3.setdefault(r["review_id"], []).append(r["seg_text"])
for rid, texts in by_rev3.items():
    offs = offsets(reviews[rid]["text"], texts)
    gold_by_rev[rid] = {s for s, e in offs[1:]}


def eval_rule(review_ids, t_text):
    """P/R/F1 правила «все абзацы + BERT>=t на неабзацных стыках» на отзывах."""
    ids = set(review_ids)
    tp = n_pred = n_gold = 0
    for rid in ids:
        gold = gold_by_rev[rid]
        b = set(para_starts[rid])
        for p in preds:
            if p["review_id"] == rid and not p["is_para"] and p["prob"] >= t_text:
                b.add(p["gap_pos"])
        tp += len(b & gold)
        n_pred += len(b)
        n_gold += len(gold)
    P = tp / n_pred if n_pred else 0.0
    R = tp / n_gold if n_gold else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return {"P": P, "R": R, "F1": F, "tp": tp, "n_pred": n_pred, "n_gold": n_gold}


all_ids = list(reviews)
rev_arr = sorted(set(groups))
bounds_by_rev = {}
tot = {"tp": 0, "n_pred": 0, "n_gold": 0}
for fold, (tr, te) in enumerate(gkf.split(rev_arr, groups=rev_arr), 1):
    tr_ids = [rev_arr[i] for i in tr]
    te_ids = [rev_arr[i] for i in te]
    best_t, best_f = 0.5, -1.0
    for t in GRID:
        f = eval_rule(tr_ids, t)["F1"]
        if f > best_f:
            best_f, best_t = f, t
    m = eval_rule(te_ids, best_t)
    print(f"fold {fold}: t_text={best_t:.2f} "
          f"P={m['P']:.3f} R={m['R']:.3f} F1={m['F1']:.3f}")
    for k in tot:
        tot[k] += m[k]
    for rid in te_ids:  # OOF-границы для сегментов В6
        b = set(para_starts[rid])
        for p in preds:
            if p["review_id"] == rid and not p["is_para"] and p["prob"] >= best_t:
                b.add(p["gap_pos"])
        bounds_by_rev[rid] = b

P = tot["tp"] / tot["n_pred"]
R = tot["tp"] / tot["n_gold"]
F = 2 * P * R / (P + R)
print(f"\n== В6: все абзацные границы + BERT-границы внутри абзацев ==")
print(f"P={P:.3f} R={R:.3f} F1={F:.3f}   (бейзлайн В1 = 0.712)")
print(f"границ всего: {tot['n_pred']} (абзацных {n_para_all}, "
      f"добавлено BERT: {tot['n_pred'] - n_para_all})")

# --------- сегменты В6: режем текст по OOF-границам (символьным оффсетам)
total = 0
with open("segments_v6_crossseg.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["review_id", "sentiment_doc", "seg_num", "seg_len", "seg_text"])
    for rid in reviews:
        text = reviews[rid]["text"]
        cuts = [0] + sorted(bounds_by_rev.get(rid, set())) + [len(text)]
        segs = [text[a:b].strip() for a, b in zip(cuts, cuts[1:])]
        segs = [s for s in segs if s]
        for i, s in enumerate(segs, 1):
            w.writerow([rid, reviews[rid]["sentiment"], i, len(s), s])
        total += len(segs)
print(f"segments_v6_crossseg.csv: {total} segments, avg {total/len(reviews):.1f}")

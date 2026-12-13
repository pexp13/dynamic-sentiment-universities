"""Калибровка тона rubert (и nlp.js) по эталону УрФУ: можно ли без LLM получить шкалу −2…+2.

Эталон — сегменты предразметки ../segments/pre_annotation_llm.json (84 отзыва; «смешанные» не входят).
Признаки сегмента: вероятности rubert-tiny2 (neg / neu / pos) и оценки словарной nlp.js.
Способы, все — с перекрёстной проверкой по отзывам (5 частей, отзыв целиком в одной части):
  A  метка rubert как есть (только три класса);
  B  пороги на s = P(pos) − P(neg), подобранные по macro-F1 на обучающих частях;
  C  логистическая регрессия на вероятностях rubert;
  D  то же + признаки nlp.js.
Метрики: три класса — точность, macro-F1; шкала −2…+2 — точное совпадение, ±1 балл, Спирмен.

Выход: отчёт в консоль и data/calibration_report.txt
Запуск: python calibrate_tone.py
"""
import csv
import json
import os
import subprocess
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from score_validation import LABELS, TONE3, TONE_NUM, f1_report, spearman
from vkapi import HERE

ROOT = HERE.parent
RUBERT = "seara/rubert-tiny2-russian-sentiment"


def gold_segments():
    texts = {r["id"]: r["text"] for r in csv.DictReader(
        open(ROOT / "tabiturient_parser" / "urfu_reviews.csv", encoding="utf-8-sig"))}
    pre = json.load(open(ROOT / "segments" / "pre_annotation_llm.json", encoding="utf-8"))
    out = []
    for rid, p in pre.items():
        T = texts[rid]
        starts = [0] + p["bounds"]
        for s, e in zip(starts, p["bounds"] + [len(T)]):
            tone = p["attrs"][str(s)]["tone"]
            t = T[s:e].strip()
            if t and tone in TONE_NUM:
                out.append((rid, t, tone))
    return out


def rubert_probs(texts):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(RUBERT)
    model = AutoModelForSequenceClassification.from_pretrained(RUBERT).eval()
    idx = {v: k for k, v in model.config.id2label.items()}
    order = [idx["negative"], idx["neutral"], idx["positive"]]
    out = np.zeros((len(texts), 3))
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt")
            out[i:i + 32] = model(**enc).logits.softmax(-1)[:, order].numpy()
    return out


def nlpjs_feats(texts):
    payload = "".join(json.dumps({"key": str(i), "text": t}) + "\n" for i, t in enumerate(texts))
    res = subprocess.run(["node", str(HERE / "nlpjs_batch.js")], input=payload.encode("utf-8"),
                         capture_output=True, check=True)
    feats = {}
    for line in res.stdout.decode("utf-8").splitlines():
        r = json.loads(line)
        feats[int(r["key"])] = [r["comparative"], np.sign(r["score"]) * np.log1p(abs(r["score"])), r["numHits"]]
    return np.array([feats[i] for i in range(len(texts))])


def fit_thresholds(s, y, levels):
    """Упорядоченные пороги на s под macro-F1 (координатный спуск по сетке квантилей)."""
    grid = np.quantile(s, np.linspace(0.01, 0.99, 99))
    k = len(levels) - 1
    th = list(np.quantile(s, np.linspace(0, 1, k + 2)[1:-1]))

    def score(th):
        pred = [levels[int(np.searchsorted(th, v))] for v in s]
        return macro_f1(y, pred, levels)
    best = score(th)
    for _ in range(4):
        for j in range(k):
            lo = th[j - 1] if j else -np.inf
            hi = th[j + 1] if j + 1 < k else np.inf
            for g in grid:
                if lo < g < hi:
                    cand = th[:j] + [g] + th[j + 1:]
                    sc = score(cand)
                    if sc > best:
                        best, th = sc, cand
    return th


def macro_f1(y, pred, levels):
    f = []
    for c in levels:
        tp = sum(a == c and b == c for a, b in zip(y, pred))
        fp = sum(a != c and b == c for a, b in zip(y, pred))
        fn = sum(a == c and b != c for a, b in zip(y, pred))
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        f.append(2 * p * r / (p + r) if p + r else 0)
    return sum(f) / len(f)


def main():
    segs = gold_segments()
    texts = [t for _, t, _ in segs]
    groups = [rid for rid, _, _ in segs]
    y5 = np.array([TONE_NUM[tone] for _, _, tone in segs])
    y3 = np.array([TONE3[tone] for _, _, tone in segs])
    print(f"сегментов {len(segs)}: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(y5).items())), flush=True)

    P = rubert_probs(texts)
    N = nlpjs_feats(texts)
    s = P[:, 2] - P[:, 0]
    X = {"C rubert": np.log(P + 1e-6), "D rubert+nlp.js": np.hstack([np.log(P + 1e-6), N])}

    lines = [f"Эталон: предразметка УрФУ, {len(segs)} сегментов (без «смешанных»), 84 отзыва, 5-кратная проверка по отзывам",
             "Распределение: " + ", ".join(f"{k:+d}: {v}" for k, v in sorted(Counter(y5).items()))]
    p = lines.append
    folds = list(GroupKFold(5).split(texts, groups=groups))
    to3 = {-2: "negative", -1: "negative", 0: "neutral", 1: "positive", 2: "positive"}

    def report(name, pred5=None, pred3=None):
        if pred5 is not None:
            pred3 = [to3[v] for v in pred5]
        acc, f1, conf = f1_report(list(zip(y3, pred3)))
        row = f"   {name:20} 3 класса: точность {acc:.2f}, macro-F1 {f1:.2f}"
        if pred5 is not None:
            exact = np.mean(pred5 == y5)
            near = np.mean(np.abs(pred5 - y5) <= 1)
            row += f" | −2…+2: точно {exact:.2f}, ±1 {near:.2f}, Спирмен {spearman(list(y5), list(pred5)):.2f}"
        p(row)
        return conf

    p("\nСпособы:")
    report("A метка rubert", pred3=["negative" if a.argmax() == 0 else "neutral" if a.argmax() == 1 else "positive" for a in P])
    p(f"   {'s = P(pos)−P(neg)':20} Спирмен с −2…+2 без калибровки: {spearman(list(y5), list(s)):.2f}")

    for k_levels, levels in ((3, [-1, 0, 1]), (5, [-2, -1, 0, 1, 2])):
        pred = np.zeros(len(y5), dtype=int)
        for tr, te in folds:
            yt = np.sign(y5[tr]) if k_levels == 3 else y5[tr]
            th = fit_thresholds(s[tr], list(yt), levels)
            pred[te] = [levels[int(np.searchsorted(th, v))] for v in s[te]]
        if k_levels == 3:
            report("B пороги, 3 класса", pred3=[to3[v] for v in pred])
        else:
            conf_b = report("B пороги, 5 классов", pred5=pred)

    best = None
    for name, feats in X.items():
        pred = np.zeros(len(y5), dtype=int)
        for tr, te in folds:
            m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(feats[tr], y5[tr])
            pred[te] = m.predict(feats[te])
        conf = report(name, pred5=pred)
        best = (name, pred, conf)

    name, pred, conf = best
    p(f"\nМатрица 5×5 для «{name}» (строки — эталон, столбцы — модель):")
    p("        " + "".join(f"{v:>6}" for v in range(-2, 3)))
    for g in range(-2, 3):
        p(f"   {g:+d}   " + "".join(f"{int(np.sum((y5 == g) & (pred == h))):>6}" for h in range(-2, 3)))

    text = "\n".join(lines)
    (HERE / "data" / "calibration_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

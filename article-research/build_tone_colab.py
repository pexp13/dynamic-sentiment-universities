"""Собирает Colab-ноутбук для сравнения моделей тональности на эталоне УрФУ.

Выход (папка colab/):
  calib_gold.csv          — сегменты эталона: review_id, tone (−2…+2), text (843 шт., без «смешанных»);
  tone_models_colab.ipynb — ноутбук: качает модели в Colab, считает вероятности neg/neu/pos,
                            оценивает метки как есть, пороги на P(pos) − P(neg) и логистическую
                            регрессию (5-кратная проверка по отзывам, как calibrate_tone.py),
                            отдаёт таблицу и tone_model_probs.csv с вероятностями.
Запуск: python build_tone_colab.py
"""
import csv
import json

from calibrate_tone import gold_segments
from score_validation import TONE_NUM
from vkapi import HERE

OUT = HERE / "colab"

MODELS = [
    "seara/rubert-tiny2-russian-sentiment",          # текущая модель — для сверки с локальным результатом
    "cointegrated/rubert-tiny-sentiment-balanced",
    "seara/rubert-base-cased-russian-sentiment",
    "blanchefort/rubert-base-cased-sentiment",
    "blanchefort/rubert-base-cased-sentiment-rurewiews",
    "sismetanin/xlm_roberta_large-ru-sentiment-rusentiment",
]

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                  "source": src.strip("\n").splitlines(keepends=True)})


md("""
# Модели тональности на эталоне УрФУ

Сравниваем готовые русскоязычные модели тональности на сегментах эталона (843 сегмента из 84 отзывов
об УрФУ, тон по шкале −2…+2, «смешанные» исключены). Для каждой модели:

- **A** — метка модели как есть (негатив / нейтрал / позитив);
- **B** — пороги на непрерывной оценке `P(pos) − P(neg)`, подобранные по macro-F1;
- **C** — логистическая регрессия на вероятностях модели.

B и C — с 5-кратной перекрёстной проверкой по отзывам (отзыв целиком в одной части).
Ориентир (локально, rubert-tiny2): A — точность 0,31 / macro-F1 0,33; B — 0,72 / 0,57.

**Как запустить:** Среда → Сменить среду выполнения → GPU (T4). Затем «Выполнить всё»;
в первой ячейке загрузите `calib_gold.csv`. В конце скачается `tone_model_probs.csv`.
""")

code(f"""
import os, numpy as np, pandas as pd
try:
    from google.colab import files
    if not os.path.exists("calib_gold.csv"):
        files.upload()
except ImportError:
    files = None
gold = pd.read_csv("calib_gold.csv")
MODELS = {json.dumps(MODELS, ensure_ascii=False, indent=4)}
print(len(gold), "сегментов,", gold.review_id.nunique(), "отзывов")
print(gold.tone.value_counts().sort_index().to_dict())
""")

code("""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
device = "cuda" if torch.cuda.is_available() else "cpu"

def probs_of(name, texts, bs=32):
    \"\"\"Вероятности (neg, neu, pos); у моделей с лишними классами (RuSentiment: speech, skip) —
    три нужных, перенормированные. None, если метки не распознаны.\"\"\"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    labels = {i: str(l).lower() for i, l in model.config.id2label.items()}
    pick = []
    for key in ("neg", "neu", "pos"):
        ids = [i for i, l in labels.items() if l.startswith(key)]
        if len(ids) != 1:
            print(f"  {name}: метки {labels} не распознаны, пропуск")
            return None
        pick.append(ids[0])
    out = np.zeros((len(texts), 3))
    order = np.argsort([len(t) for t in texts])
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            p = model(**enc).logits.softmax(-1)[:, pick].float().cpu().numpy()
            out[idx] = p / p.sum(1, keepdims=True)
    del model; torch.cuda.empty_cache() if device == "cuda" else None
    return out

texts = gold.text.tolist()
P = {}
for name in MODELS:
    print("→", name, flush=True)
    try:
        p = probs_of(name, texts)
    except Exception as e:
        print("  ошибка:", type(e).__name__, str(e)[:200]); p = None
    if p is not None:
        P[name] = p
""")

code("""
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, accuracy_score

y5 = gold.tone.values
y3 = np.sign(y5)
groups = gold.review_id.values
folds = list(GroupKFold(5).split(texts, groups=groups))

def macro_f1(y, pred, levels):
    return f1_score(y, pred, labels=levels, average="macro", zero_division=0)

def fit_thresholds(s, y, levels):
    \"\"\"Упорядоченные пороги на s под macro-F1 (координатный спуск по сетке квантилей).\"\"\"
    grid = np.quantile(s, np.linspace(0.01, 0.99, 99))
    k = len(levels) - 1
    th = list(np.quantile(s, np.linspace(0, 1, k + 2)[1:-1]))
    cut = lambda th, v: np.array(levels)[np.searchsorted(th, v)]
    best = macro_f1(y, cut(th, s), levels)
    for _ in range(4):
        for j in range(k):
            lo = th[j - 1] if j else -np.inf
            hi = th[j + 1] if j + 1 < k else np.inf
            for g in grid:
                if lo < g < hi:
                    cand = th[:j] + [g] + th[j + 1:]
                    sc = macro_f1(y, cut(cand, s), levels)
                    if sc > best:
                        best, th = sc, cand
    return th

def scores(pred5=None, pred3=None):
    if pred5 is not None:
        pred3 = np.sign(pred5)
    r = {"точность": accuracy_score(y3, pred3), "macro-F1": macro_f1(y3, pred3, [-1, 0, 1])}
    if pred5 is not None:
        r.update({"−2…+2 точно": np.mean(pred5 == y5), "±1 балл": np.mean(np.abs(pred5 - y5) <= 1),
                  "Спирмен": spearmanr(y5, pred5).correlation})
    return r

rows = []
for name, p in P.items():
    short = name.split("/")[-1]
    s = p[:, 2] - p[:, 0]
    rows.append({"модель": short, "способ": "A метка", **scores(pred3=p.argmax(1) - 1)})
    rows.append({"модель": short, "способ": "Спирмен s без калибровки", "Спирмен": spearmanr(y5, s).correlation})
    for levels in ([-1, 0, 1], [-2, -1, 0, 1, 2]):
        pred = np.zeros(len(y5), dtype=int)
        for tr, te in folds:
            yt = np.sign(y5[tr]) if len(levels) == 3 else y5[tr]
            th = fit_thresholds(s[tr], yt, levels)
            pred[te] = np.array(levels)[np.searchsorted(th, s[te])]
        rows.append({"модель": short, "способ": f"B пороги, {len(levels)} кл.",
                     **(scores(pred3=pred) if len(levels) == 3 else scores(pred5=pred))})
    X = np.log(p + 1e-6)
    pred = np.zeros(len(y5), dtype=int)
    for tr, te in folds:
        pred[te] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr], y5[tr]).predict(X[te])
    rows.append({"модель": short, "способ": "C лог. регрессия", **scores(pred5=pred)})

res = pd.DataFrame(rows).round(2)
pd.set_option("display.width", 200)
print(res.to_string(index=False))
""")

code("""
# Вероятности всех моделей по сегментам — для локального анализа
out = gold[["review_id", "tone"]].copy()
for name, p in P.items():
    short = name.split("/")[-1]
    for k, lab in enumerate(("neg", "neu", "pos")):
        out[f"{short}:{lab}"] = p[:, k].round(4)
out.to_csv("tone_model_probs.csv", index=False)
res.to_csv("tone_model_results.csv", index=False)
if files:
    files.download("tone_model_probs.csv")
    files.download("tone_model_results.csv")
""")


def main():
    OUT.mkdir(exist_ok=True)
    segs = gold_segments()
    with open(OUT / "calib_gold.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "tone", "text"])
        for rid, text, tone in segs:
            w.writerow([rid, TONE_NUM[tone], text])
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    (OUT / "tone_models_colab.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{OUT / 'calib_gold.csv'}: {len(segs)} сегментов; {OUT / 'tone_models_colab.ipynb'}")


if __name__ == "__main__":
    main()

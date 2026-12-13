"""Тон −2…+2 для сегментов корпуса: калибровка связки двух моделей на эталоне УрФУ.

Обучение — на всех 843 сегментах эталона (colab/tone_model_probs.csv, вероятности из tone_models_colab.ipynb):
  основной тон — логистическая регрессия на логарифмах вероятностей seara rubert-base и blanchefort rurewiews
  (на эталоне при 5-кратной проверке по отзывам: точность 0,78, macro-F1 0,71, точно 0,59, ±1 балл 0,86);
  запасной (для RQ5) — пороги на среднем s = P(pos) − P(neg) двух моделей (0,78 / 0,64 / 0,54 / 0,88).
Применение — к colab/tone_corpus_probs.csv.gz из tone_corpus_colab.ipynb.

Выход: data/sent_ens.jsonl — {key, tone, tone_thr, s, p_seara: [neg, neu, pos], p_rurewiews: [...]}
Запуск: python apply_tone.py [путь к tone_corpus_probs.csv.gz] [путь к выходу, по умолчанию data/sent_ens.jsonl]
"""
import json
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from calibrate_tone import fit_thresholds
from vkapi import HERE

GOLD_NAMES = {"seara": "rubert-base-cased-russian-sentiment",
              "rurewiews": "rubert-base-cased-sentiment-rurewiews"}
LEVELS = [-2, -1, 0, 1, 2]
LAB = ("neg", "neu", "pos")


def feats(df, names):
    return np.log(np.hstack([df[[f"{names[m]}:{k}" for k in LAB]].values for m in ("seara", "rurewiews")]) + 1e-6)


def mean_s(df, names):
    return np.mean([df[f"{names[m]}:pos"].values - df[f"{names[m]}:neg"].values for m in ("seara", "rurewiews")], axis=0)


def main():
    gold = pd.read_csv(HERE / "colab" / "tone_model_probs.csv")
    y = gold.tone.values
    lr = LogisticRegression(max_iter=3000, class_weight="balanced").fit(feats(gold, GOLD_NAMES), y)
    th = fit_thresholds(mean_s(gold, GOLD_NAMES), list(y), LEVELS)
    print("пороги на среднем s:", [round(float(t), 3) for t in th])

    path = sys.argv[1] if len(sys.argv) > 1 else HERE / "colab" / "tone_corpus_probs.csv.gz"
    corp = pd.read_csv(path)
    names = {m: m for m in GOLD_NAMES}
    tone = lr.predict(feats(corp, names))
    s = mean_s(corp, names)
    tone_thr = np.array(LEVELS)[np.searchsorted(th, s)]

    out = sys.argv[2] if len(sys.argv) > 2 else HERE / "data" / "sent_ens.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for i, k in enumerate(corp.key.values):
            f.write(json.dumps({
                "key": k, "tone": int(tone[i]), "tone_thr": int(tone_thr[i]), "s": round(float(s[i]), 4),
                "p_seara": [round(float(corp.at[i, f"seara:{l}"]), 4) for l in LAB],
                "p_rurewiews": [round(float(corp.at[i, f"rurewiews:{l}"]), 4) for l in LAB],
            }) + "\n")
    agree = np.mean(tone == tone_thr)
    print(f"сегментов {len(corp)} → {out}")
    print("тон (регрессия):", dict(sorted(Counter(tone.tolist()).items())))
    print("тон (пороги):   ", dict(sorted(Counter(tone_thr.tolist()).items())))
    print(f"совпадение двух вариантов: {agree:.2f}, ±1 балл: {np.mean(abs(tone - tone_thr) <= 1):.2f}")


if __name__ == "__main__":
    main()

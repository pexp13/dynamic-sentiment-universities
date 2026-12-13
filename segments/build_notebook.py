# -*- coding: utf-8 -*-
"""Генерирует boundary_classifier_colab.ipynb — Colab-ноутбук с
cross-segment классификатором границ (Lukasik et al., 2020) на
rubert-tiny2 и ai-forever/ruBert-base."""
import json

cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": src.splitlines(keepends=True)})


def code(src):
    cells.append({"cell_type": "code", "metadata": {}, "outputs": [],
                  "execution_count": None,
                  "source": src.splitlines(keepends=True)})


md("""# Классификатор границ тональных сегментов (cross-segment, Lukasik et al. 2020)

Задача: бинарная классификация стыков соседних предложений — проходит ли здесь граница
тонального сегмента (эталон В3). Модель видит контекст слева и справа от стыка одной
последовательностью `[CLS] left [SEP] right [SEP]` и предсказывает по `[CLS]`.

**Данные:** `boundary_dataset.csv` (загрузите при запросе ниже) — 2321 стык из 84 отзывов
об УрФУ, 585 положительных (25.2%). Разметка — тональные сегменты В3
(«единство объекта оценки + однородность тона»).

**Потолок:** 84.8% границ В3 проходят по стыкам предложений (остальные — внутри
предложений, модель их физически не может найти). Recall и F1 считаем двумя способами:
по достижимым границам (585) и честно по всем границам В3 (690, `*_full`).

**Бейзлайны, которые надо бить (boundary-метрики против В3, весь корпус):**

| Вариант | P | R | F1 |
|---|---|---|---|
| В1 · Абзацы | 76.9% | 66.2% | **71.2%** |
| В2 · Предложения | 25.2% | 84.8% | 38.9% |
| В4 · TextTiling | 24.9% | 27.7% | 26.2% |
| В5 · C99 | 31.8% | 27.1% | 29.3% |

**Валидация:** GroupKFold по отзывам (7 фолдов) — стыки одного отзыва никогда не
разъезжаются между train и test. Порог подбирается на внутреннем dev-сплите каждого
фолда. Каждый стык корпуса предсказывается ровно один раз → метрики напрямую
сравнимы с таблицей выше.

**План:** сначала `cointegrated/rubert-tiny2` (быстрая разведка, идёт даже на CPU),
затем `ai-forever/ruBert-base` (нужна GPU: Runtime → Change runtime type → T4).""")

code("""%pip install -q -U transformers datasets accelerate scikit-learn pandas""")

code("""# Загрузка датасета: выберите boundary_dataset.csv
import os
if not os.path.exists("boundary_dataset.csv"):
    from google.colab import files
    files.upload()
assert os.path.exists("boundary_dataset.csv"), "нужен boundary_dataset.csv"
""")

code("""import numpy as np
import pandas as pd
import torch

data = pd.read_csv("boundary_dataset.csv", encoding="utf-8-sig")
data["left"] = data["left"].fillna("")
data["right"] = data["right"].fillna("")
N_GOLD_TOTAL = 690          # все внутренние границы В3 (включая внутри-предложенческие)

print(data.shape, "| positives:", data.label.sum(),
      f"({100*data.label.mean():.1f}%) | reviews:", data.review_id.nunique())
print("устройство:", "GPU: " + torch.cuda.get_device_name(0)
      if torch.cuda.is_available() else "CPU")
data.head(3)""")

code("""from datasets import Dataset
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)


def boundary_metrics(labels, preds, n_gold_total=None):
    labels, preds = np.asarray(labels), np.asarray(preds)
    tp = int(((labels == 1) & (preds == 1)).sum())
    n_pred, n_gold = int((preds == 1).sum()), int((labels == 1).sum())
    P = tp / n_pred if n_pred else 0.0
    R = tp / n_gold if n_gold else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    out = {"P": P, "R": R, "F1": F, "tp": tp, "n_pred": n_pred}
    if n_gold_total:
        Rf = tp / n_gold_total
        out["R_full"] = Rf
        out["F1_full"] = 2 * P * Rf / (P + Rf) if P + Rf else 0.0
    return out


def pick_threshold(probs, labels):
    best_t, best_f = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        f = boundary_metrics(labels, (probs >= t).astype(int))["F1"]
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t


def run_cv(model_name, n_folds=7, epochs=4, lr=2e-5, batch=16, max_len=256, seed=42):
    tok = AutoTokenizer.from_pretrained(model_name)
    collator = DataCollatorWithPadding(tokenizer=tok)

    def tokenize(b):
        return tok(b["left"], b["right"], truncation="longest_first",
                   max_length=max_len)

    def to_ds(df):
        ds = Dataset.from_pandas(df[["left", "right", "label"]], preserve_index=False)
        return ds.map(tokenize, batched=True, remove_columns=["left", "right"])

    groups = data.review_id.values
    probs_all = np.zeros(len(data))
    preds_all = np.zeros(len(data), dtype=int)
    gkf = GroupKFold(n_splits=n_folds)
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(data, groups=groups), 1):
        tr_df = data.iloc[tr_idx]
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        sub_tr, sub_dev = next(gss.split(tr_df, groups=tr_df.review_id.values))
        d_tr, d_dev, d_te = (to_ds(tr_df.iloc[sub_tr]), to_ds(tr_df.iloc[sub_dev]),
                             to_ds(data.iloc[te_idx]))
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2)
        args = TrainingArguments(
            output_dir="out", per_device_train_batch_size=batch,
            per_device_eval_batch_size=64, num_train_epochs=epochs,
            learning_rate=lr, weight_decay=0.01, warmup_ratio=0.1,
            logging_steps=200, save_strategy="no",
            fp16=torch.cuda.is_available(), report_to="none", seed=seed)
        trainer = Trainer(model=model, args=args, train_dataset=d_tr,
                          data_collator=collator)
        trainer.train()

        def probs_of(ds):
            logits = trainer.predict(ds).predictions
            return torch.softmax(torch.tensor(logits), -1)[:, 1].numpy()

        thr = pick_threshold(probs_of(d_dev), tr_df.iloc[sub_dev].label.values)
        p_te = probs_of(d_te)
        probs_all[te_idx] = p_te
        preds_all[te_idx] = (p_te >= thr).astype(int)
        m = boundary_metrics(data.iloc[te_idx].label.values, preds_all[te_idx])
        print(f"fold {fold}/{n_folds}: thr={thr:.2f} "
              f"P={m['P']:.3f} R={m['R']:.3f} F1={m['F1']:.3f}")
        del model, trainer
        torch.cuda.empty_cache()
    m = boundary_metrics(data.label.values, preds_all, N_GOLD_TOTAL)
    print(f"\\n== {model_name} ==")
    print(f"по достижимым границам: P={m['P']:.3f} R={m['R']:.3f} F1={m['F1']:.3f}")
    print(f"по всем границам В3:    P={m['P']:.3f} R={m['R_full']:.3f} "
          f"F1={m['F1_full']:.3f}   <- сравнивать с бейзлайнами")
    return {"model": model_name, "probs": probs_all, "preds": preds_all,
            "metrics": m}


RESULTS = {}""")

md("""## Шаг 1 — rubert-tiny2 (быстрая разведка)

~29M параметров: на T4 весь прогон занимает несколько минут, на CPU — порядка
20–30 минут.""")

code("""RESULTS["tiny2"] = run_cv("cointegrated/rubert-tiny2", epochs=5, lr=3e-5)""")

md("""## Шаг 2 — ai-forever/ruBert-base

~178M параметров, нужна GPU (T4 хватает). 7 фолдов — ориентировочно 20–40 минут.
Если tiny2 показал себя плохо (F1_full сильно ниже 71.2%), всё равно стоит прогнать:
на маленьких данных большая модель нередко даёт +5–10 пунктов F1.""")

code("""RESULTS["base"] = run_cv("ai-forever/ruBert-base", epochs=4, lr=2e-5)""")

md("""## Итог: сравнение с бейзлайнами""")

code("""BASELINES = [
    ("В1 · Абзацы", .769, .662, .712),
    ("В2 · Предложения", .252, .848, .389),
    ("В4 · TextTiling", .249, .277, .262),
    ("В5 · C99", .318, .271, .293),
]
rows = [{"вариант": n, "P": p, "R": r, "F1": f} for n, p, r, f in BASELINES]
for key, res in RESULTS.items():
    m = res["metrics"]
    rows.append({"вариант": f"В6 · cross-segment {res['model']}",
                 "P": m["P"], "R": m["R_full"], "F1": m["F1_full"]})
tbl = pd.DataFrame(rows).sort_values("F1", ascending=False)
tbl[["P", "R", "F1"]] = (tbl[["P", "R", "F1"]] * 100).round(1)
tbl""")

code("""# Сохраняем предсказания лучшей модели — для добавления В6 в дашборд
best = max(RESULTS.values(), key=lambda r: r["metrics"]["F1_full"])
out = data[["review_id", "gap_pos", "label"]].copy()
out["prob"] = best["probs"].round(4)
out["pred"] = best["preds"]
name = "boundary_predictions_" + best["model"].split("/")[-1] + ".csv"
out.to_csv(name, index=False, encoding="utf-8-sig")
print("сохранено:", name, "| предсказанных границ:", int(out.pred.sum()))
try:
    from google.colab import files
    files.download(name)
except Exception:
    pass""")

md("""## Разбор ошибок

Пропущенные границы (FN) — где модель не увидела смену объекта/тона; ложные (FP) —
где увидела лишнюю. Полезно посмотреть глазами: FN часто оказываются сменой тона без
смены лексики — кандидатами на sentiment-подсказку во второй итерации.""")

code("""def show(df, title, k=8):
    print("=" * 30, title, "=" * 30)
    for _, r in df.head(k).iterrows():
        print(f"[#{r.review_id} @ {r.gap_pos}  prob={r.prob:.2f}]")
        print("  <<", r.left[-160:].replace(chr(10), " "))
        print("  >>", r.right[:160].replace(chr(10), " "), chr(10))

an = data.copy()
an["prob"], an["pred"] = best["probs"], best["preds"]
show(an[(an.label == 1) & (an.pred == 0)].sort_values("prob"),
     "FN: пропущенные границы (самые уверенные ошибки)")
show(an[(an.label == 0) & (an.pred == 1)].sort_values("prob", ascending=False),
     "FP: лишние границы (самые уверенные ошибки)")""")

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "cells": [dict(c, id=f"cell-{i}") for i, c in enumerate(cells)],
}
with open("boundary_classifier_colab.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("boundary_classifier_colab.ipynb written,",
      len(cells), "cells")

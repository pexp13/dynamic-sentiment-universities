"""Устойчивость RQ1–RQ2 к сегментатору: v3 (облачная разметка Opus) против v4 на тех же 399 отзывах.

Варианты (одни и те же отзывы «Табитуриента», от 3 сегментов во всех вариантах):
  v4 + связка   — основной метод: сегменты v4, тон data/sent_ens.jsonl;
  v3 + Opus     — сегменты и тон из облачной разметки (data/segments_v3cloud.jsonl), смешанные сегменты отброшены;
  v3 + связка   — сегменты v3, тон той же связкой моделей (data/sent_ens_v3.jsonl, если уже посчитан в Colab);
                  отличается от v4 только границами.
Признаки и типы — как в analyze_rq12.py; тип финала без маркера совета (для v3 маркеры не считались).
Позиции сравниваются OLS с ошибками, кластеризованными по вузу (на 399 отзывах смешанные модели неустойчивы).

Выход: data/robust_v3_report.txt
Запуск: python robust_v3.py
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analyze_rq12 import POS_ORDER, TYPES, ci, final_type, load, ols_cluster, traj_type
from sentiment import key_of
from vkapi import HERE

POSITIONS = json.load(open(HERE / "cloud_v3" / "positions.json", encoding="utf-8"))


def features(doc_id, segs, m):
    """segs — [(тон, тема)] по порядку; признаки текста как в analyze_rq12."""
    t = [s[0] for s in segs]
    n = len(t)
    signs = [int(np.sign(x)) for x in t if x != 0]
    return {"doc_id": doc_id, **m, "n_seg": n, "mean": np.mean(t), "start": t[0], "end": t[-1],
            "end_minus_mean": t[-1] - np.mean(t), "min_pos": int(np.argmin(t)) / (n - 1),
            "sign_changes": sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1]),
            "type": traj_type(t), "final": final_type(t, False), "bins": t}


def variants():
    tone, _, meta = load()
    out = {"v4 + связка": {}, "v3 + Opus": {}}
    for l in open(HERE / "data" / "segments.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["method"] == "v4" and d["doc_id"] in POSITIONS:
            out["v4 + связка"][d["doc_id"]] = [(tone[key_of(s["text"])]["tone"], s["theme"])
                                              for s in d["segments"] if key_of(s["text"]) in tone]
    v3 = [json.loads(l) for l in open(HERE / "data" / "segments_v3cloud.jsonl", encoding="utf-8")]
    n_mixed = sum(s["mixed"] for d in v3 for s in d["segments"])
    for d in v3:
        out["v3 + Opus"][d["doc_id"]] = [(s["tone"], s["theme"]) for s in d["segments"] if not s["mixed"]]
    ens3 = HERE / "data" / "sent_ens_v3.jsonl"
    if ens3.exists():
        t3 = {json.loads(l)["key"]: json.loads(l)["tone"] for l in open(ens3, encoding="utf-8")}
        out["v3 + связка"] = {d["doc_id"]: [(t3[key_of(s["text"])], s["theme"]) for s in d["segments"] if key_of(s["text"]) in t3]
                              for d in v3}
    return out, meta, n_mixed, sum(len(d["segments"]) for d in v3)


def main():
    out, meta, n_mixed, n_v3 = variants()
    ids = sorted(set.intersection(*[{k for k, v in o.items() if len(v) >= 3} for o in out.values()]))
    L = []
    p = L.append
    p(f"Отзывов в выборке: {len(POSITIONS)}; от 3 сегментов во всех вариантах: {len(ids)}. "
      f"Смешанных сегментов v3 (отброшены в «v3 + Opus»): {n_mixed} из {n_v3} ({n_mixed / n_v3:.0%}).")
    if "v3 + связка" not in out:
        p("Вариант «v3 + связка» не посчитан: нет data/sent_ens_v3.jsonl (tone_v3_colab.ipynb → apply_tone.py).")
    dfs, segs_long = {}, {}
    for name, o in out.items():
        rows = [features(i, o[i], meta[i]) for i in ids]
        dfs[name] = pd.DataFrame(rows)
        segs_long[name] = pd.DataFrame([{"doc_id": i, "position": meta[i]["position"], "rel": k / (len(o[i]) - 1),
                                         "tone": x, "theme": th} for i in ids for k, (x, th) in enumerate(o[i])])
    names = list(dfs)
    col = "".join(f"{n:>16}" for n in names)

    p("\n=== RQ1. Форма траектории: средний тон по пятым частям текста")
    p(f"   {'часть':10}{col}")
    for b in range(5):
        vals = []
        for n in names:
            s = segs_long[n]
            g = s[np.minimum((s.rel * 5).astype(int), 4) == b]
            vals.append(f"{g.tone.mean():+16.2f}")
        p(f"   {b * 20:3d}–{b * 20 + 20:3d} %" + "".join(vals))
    p(f"   {'финал − ср.':10}" + "".join(f"{ci(dfs[n].end_minus_mean)[0]:+10.2f} ± {ci(dfs[n].end_minus_mean)[1]:.2f}" for n in names))
    p(f"   {'начало − ср.':10}" + "".join(f"{(dfs[n].start - dfs[n]['mean']).mean():+16.2f}" for n in names))
    p(f"   {'смен знака':10}" + "".join(f"{dfs[n].sign_changes.mean():16.1f}" for n in names))
    p(f"   {'сегм./отзыв':10}" + "".join(f"{dfs[n].n_seg.mean():16.1f}" for n in names))
    p(f"   {'есть смена':10}" + "".join(f"{np.mean(dfs[n].sign_changes > 0):16.0%}" for n in names))

    p("\n   Типы траекторий (доли):")
    for t_ in TYPES:
        p(f"   {t_:22}" + "".join(f"{np.mean(dfs[n].type == t_):10.0%}" for n in names))
    p("   Типы финала (без маркера совета):")
    finals = sorted(set().union(*[set(dfs[n].final) for n in names]))
    for f_ in finals:
        p(f"   {f_:22}" + "".join(f"{np.mean(dfs[n].final == f_):10.0%}" for n in names))

    p("\n   Согласие с основным методом по отзывам (Спирмен; совпадение типа):")
    base = dfs[names[0]]
    for n in names[1:]:
        d = dfs[n]
        p(f"   {n}: средний тон {spearmanr(base['mean'], d['mean'])[0]:.2f}, первый сегмент {spearmanr(base.start, d.start)[0]:.2f}, "
          f"последний {spearmanr(base.end, d.end)[0]:.2f}; тип траектории совпал {np.mean(base.type == d.type):.0%}, "
          f"тип финала {np.mean(base.final == d.final):.0%}")

    p("\n=== RQ1. Объекты: средний тон темы (тем от 30 сегментов во всех вариантах)")
    ths = {n: segs_long[n].groupby("theme").tone.agg(["count", "mean"]) for n in names}
    common = [t for t in ths[names[0]].index if all(t in ths[n].index and ths[n].loc[t, "count"] >= 30 for n in names)]
    common.sort(key=lambda t: ths[names[0]].loc[t, "mean"])
    for t in common:
        p(f"   {t:26}" + "".join(f"{ths[n].loc[t, 'mean']:+10.2f}" for n in names))
    for n in names[1:]:
        p(f"   порядок тем: Спирмен с основным {spearmanr([ths[names[0]].loc[t, 'mean'] for t in common], [ths[n].loc[t, 'mean'] for t in common])[0]:.2f} ({n})")

    p("\n=== RQ2. Позиции (OLS; база — студент; контроль log числа сегментов и года; ошибки кластеризованы по вузу)")
    feats = [("mean", "средний тон"), ("start", "первый сегмент"), ("end", "последний сегмент"),
             ("end_minus_mean", "финал − среднее"), ("min_pos", "положение минимума")]
    for n in names:
        p(f"   — {n}")
        d = dfs[n][dfs[n].position.isin(["студент", "выпускник", "отчисленный"])]
        X = np.column_stack([np.ones(len(d)), (d.position == "выпускник").astype(float), (d.position == "отчисленный").astype(float),
                             np.log(d.n_seg), d.year - 2020])
        for f, lab in feats:
            b, se, pv = ols_cluster(d[f].values, X, d.vuz.values)
            p(f"     {lab:20} выпускник {b[1]:+.2f} (p={pv[1]:.3f}); отчисленный {b[2]:+.2f} (p={pv[2]:.3f})")
        p("     средние по позициям: " + "; ".join(f"{q} {dfs[n][dfs[n].position == q]['mean'].mean():+.2f} (n={sum(dfs[n].position == q)})"
                                             for q in POS_ORDER if sum(dfs[n].position == q)))

    text = "\n".join(L)
    (HERE / "data" / "robust_v3_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

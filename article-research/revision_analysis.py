"""Анализы для доработки по рецензии 1 (декабрь 2026).

A. Документ против траектории (гипотеза 2): какие различия позиций видны по тональности целого отзыва,
   а какие только по траектории. На тех же 3720 отзывах «Табитуриента» (от 3 сегментов, data/doc_features.csv):
   — документный уровень: оценка, поставленная автором, и средняя тональность сегментов;
   — траектория: начало, положение минимума, финал, смены знака, тип траектории;
   — главное: различия формы траектории при равной общей тональности (OLS с кластеризацией по вузу,
     контроль средней тональности отзыва, log числа слов, года), в том числе внутри отзывов
     с одинаковой оценкой автора.
B. Площадки на сопоставимом материале (гипотеза 4): студенты «Табитуриента» только из тех же вузов,
   что во «ВКонтакте», и за тот же период; единый критерий оценочного текста для обеих площадок
   (от 20 слов и хотя бы один ненейтральный сегмент); плюс цепочка отбора постов ВК 424 → 383 → 247.

Выход: data/revision_report.txt
Запуск: python revision_analysis.py
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from analyze_rq12 import TYPES, ols_cluster
from analyze_rq34 import GROUPS, LABEL, load as load34
from sentiment import key_of
from vkapi import HERE

POS3 = ["студент", "выпускник", "отчисленный"]


def part_a(p):
    df = pd.read_csv(HERE / "data" / "doc_features.csv")
    t = df[(df.source == "tabiturient") & (df.n_seg >= 3) & df.position.isin(POS3)].copy()
    p(f"=== A. Документ против траектории («Табитуриент», от 3 сегментов, позиции {', '.join(POS3)}: n={len(t)})")

    p("\n   Документный уровень: оценка, поставленная автором (доли), и средняя тональность сегментов")
    ct = pd.crosstab(t.position, t.author_tone, normalize="index").reindex(POS3)
    for pos in POS3:
        r = ct.loc[pos]
        p(f"   {pos:12} отриц. {r.get('negative', 0):4.0%}  нейтр. {r.get('neutral', 0):4.0%}  полож. {r.get('positive', 0):4.0%}   "
          f"средняя тональность {t[t.position == pos]['mean'].mean():+.2f}")
    chi2, pv, dof, _ = chi2_contingency(pd.crosstab(t.position, t.author_tone))
    p(f"   оценка автора × позиция: χ²={chi2:.1f}, df={dof}, p={pv:.2g}")

    t["log_words"] = np.log(t.n_words)
    t["year_c"] = t.year - 2020
    t["neg_runs"] = (t.type == "ровно негативная").astype(float)
    t["n2p"] = (t.type == "негатив → позитив").astype(float)
    t["p_dip"] = (t.type == "позитив с провалом").astype(float)
    feats = [("start", "первый сегмент"), ("start_minus_mean", "начало − среднее"), ("min_pos", "положение минимума"),
             ("end_minus_mean", "финал − среднее"), ("sign_changes", "смен знака"),
             ("neg_runs", "доля «ровно негативных»"), ("n2p", "доля «от негатива к позитиву»"), ("p_dip", "доля «позитив с провалом»")]
    t["start_minus_mean"] = t.start - t["mean"]

    def block(d, title, extra_controls):
        p(f"\n   {title} (n={len(d)}; OLS, ошибки кластеризованы по вузу; база — студент)")
        for f, lab in feats:
            dd = d.dropna(subset=[f])
            cols = [np.ones(len(dd)), (dd.position == "выпускник").astype(float), (dd.position == "отчисленный").astype(float),
                    dd.log_words, dd.year_c] + [dd[c] for c in extra_controls]
            b, se, pv = ols_cluster(dd[f].values, np.column_stack(cols), dd.vuz.values)
            p(f"     {lab:30} выпускник {b[1]:+.3f} (p={pv[1]:.3f})   отчисленный {b[2]:+.3f} (p={pv[2]:.3f})")

    block(t, "Без учета общей тональности", [])
    block(t, "При равной средней тональности отзыва (контроль: средняя тональность)", ["mean"])
    for at in ("negative", "positive", "neutral"):
        d = t[t.author_tone == at]
        if d.position.value_counts().min() >= 15:
            block(d, f"Только отзывы с оценкой автора «{at}» (+ контроль средней тональности)", ["mean"])
    p("\n   Типы траекторий по позициям внутри одинаковой оценки автора (доли)")
    for at in ("negative", "positive"):
        d = t[t.author_tone == at]
        c = pd.crosstab(d.position, d.type, normalize="index").reindex(POS3)
        raw = pd.crosstab(d.position, d.type)
        chi2, pv, dof, _ = chi2_contingency(raw)
        p(f"   оценка «{at}»: χ²={chi2:.1f}, df={dof}, p={pv:.2g}; n по позициям: "
          + ", ".join(f"{q} {sum(d.position == q)}" for q in POS3))
        for q in POS3:
            p(f"     {q:12}" + "".join(f" {ty[:18]} {c.loc[q].get(ty, 0):4.0%};" for ty in TYPES if ty != "нейтральная"))


def part_b(p):
    tone, mk, meta = load34()
    rows = []
    for l in open(HERE / "data" / "segments.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["method"] != "v4" or d["doc_id"] not in meta:
            continue
        src, pos, vuz, year = meta[d["doc_id"]]
        if pos != "студент":
            continue
        segs = [s for s in d["segments"] if key_of(s["text"]) in tone and key_of(s["text"]) in mk]
        if not segs:
            continue
        r = {"doc_id": d["doc_id"], "source": src, "vuz": vuz, "year": year,
             "n_words": sum(mk[key_of(s["text"])]["n_words"] for s in segs),
             "nonneutral": any(tone[key_of(s["text"])] != 0 for s in segs),
             "tone": np.mean([tone[key_of(s["text"])] for s in segs])}
        for g in GROUPS:
            r[g] = sum(mk[key_of(s["text"])].get(g, 0) for s in segs)
        rows.append(r)
    doc = pd.DataFrame(rows)
    for g in GROUPS:
        doc[f"r_{g}"] = doc[g] / doc.n_words * 1000

    vk_all = sum(1 for l in open(HERE / "data" / "vk_labeled.jsonl", encoding="utf-8") if json.loads(l).get("status") == "студент")
    vk = doc[doc.source == "vk"]
    p(f"\n=== B. Площадки на сопоставимом материале (студенты)")
    p(f"   Цепочка отбора ВК: статус «студент» найден у {vk_all} постов; есть сегменты с тональностью и маркерами — {len(vk)}; "
      f"от 20 слов — {sum(vk.n_words >= 20)}; из них хотя бы один ненейтральный сегмент — {sum((vk.n_words >= 20) & vk.nonneutral)}")

    dates = {}
    for l in open(HERE / "data" / "tabiturient_clean.jsonl", encoding="utf-8"):
        d = json.loads(l)
        dates[d["id"]] = d["date"][:10]
    vk_vuz = set(vk.vuz) - {"сеть"}
    tab = doc[doc.source == "tabiturient"].copy()
    tab["date"] = tab.doc_id.map(dates)
    ok = lambda d: d[(d.n_words >= 20) & d.nonneutral]
    variants = {
        "как в статье (Табитуриент все, ВК оценочные)": (doc[(doc.source == "tabiturient") & (doc.n_words >= 20)], ok(vk)),
        "единый критерий оценочности": (ok(tab), ok(vk)),
        "единый критерий + те же вузы": (ok(tab[tab.vuz.isin(vk_vuz)]), ok(vk[vk.vuz.isin(vk_vuz)])),
        "единый критерий + те же вузы + тот же период (10.2023–09.2026)":
            (ok(tab[tab.vuz.isin(vk_vuz) & (tab.date >= "2023-10-01") & (tab.date <= "2026-09-30")]), ok(vk[vk.vuz.isin(vk_vuz)])),
    }
    show = ["мы", "они", "вы", "я", "свои_слова", "офиц_слова", "чужие_слова", "интенсификаторы", "советы", "капс"]
    for name, (a, b) in variants.items():
        both = pd.concat([a.assign(vk=0), b.assign(vk=1)])
        p(f"\n   — {name}: Табитуриент {len(a)}, ВК {len(b)}; медиана слов {a.n_words.median():.0f} / {b.n_words.median():.0f}; "
          f"средняя тональность {a.tone.mean():+.2f} / {b.tone.mean():+.2f}")
        for g in show:
            X = np.column_stack([np.ones(len(both)), both.vk.values, np.log(both.n_words.values)])
            bb, se, pv = ols_cluster(both[f"r_{g}"].values, X, both.vuz.values)
            p(f"     {LABEL[g]:16} {a[f'r_{g}'].mean():7.2f} {b[f'r_{g}'].mean():7.2f}   ВК − Таб. {bb[1]:+6.2f} (p={pv[1]:.3f})")
        we = lambda d: d["мы"].sum() / max(1, d[["мы", "они"]].sum().sum())
        p(f"     доля «мы» среди «мы»+«они»: {we(a):.2f} / {we(b):.2f}")


def main():
    L = []
    part_a(L.append)
    part_b(L.append)
    text = "\n".join(L)
    (HERE / "data" / "revision_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

"""RQ1–RQ2: траектории оценки, объекты и финалы; сравнение по позициям авторов.

Сегменты — v4 (data/segments.jsonl), тон −2…+2 — data/sent_ens.jsonl (поле tone; tone_thr — для проверки),
маркер совета — data/markers.jsonl. Позиция: «Табитуриент» — поле статуса; ВК — самоназвание (vk_labeled.jsonl).

Признаки текста: число сегментов, средний тон, тон первого и последнего сегмента, финал минус среднее,
положение самого негативного / позитивного сегмента (0 — начало, 1 — конец), число смен знака
(нейтральные сегменты знак не прерывают), тип траектории по знакам начала и конца и наличию
противоположного знака внутри, тип финала.

RQ2: средние по позициям с 95 % интервалами; смешанная линейная модель (случайный свободный член вуза, REML)
и для сравнения OLS с ошибками, кластеризованными по вузу; база — студент, контроль
логарифма длины и года, стандартные ошибки кластеризованы по вузу (CR1).

Выход: data/doc_features.csv, data/rq12_report.txt, article/fig1_trajectories.png, article/fig2_objects.png
Запуск: python analyze_rq12.py [--tone tone_thr]
"""
import argparse
import json
import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from sentiment import key_of
from vkapi import HERE

TAB_POS = {"Абитуриент этого вуза": "абитуриент", "Студент этого вуза": "студент",
           "Выпускник этого вуза": "выпускник", "Отчисленный": "отчисленный"}
POS_ORDER = ["абитуриент", "студент", "выпускник", "отчисленный"]
POS_EN = {"абитуриент": "applicant", "студент": "student", "выпускник": "graduate", "отчисленный": "expelled"}
TYPES = ["ровно негативная", "ровно позитивная", "негатив → позитив", "позитив → негатив",
         "негатив с просветом", "позитив с провалом", "нейтральная"]


def sign_runs(tones):
    s = [int(np.sign(t)) for t in tones if t != 0]
    runs = [x for i, x in enumerate(s) if i == 0 or x != s[i - 1]]
    return runs


def traj_type(tones):
    r = sign_runs(tones)
    if not r:
        return "нейтральная"
    a, b = r[0], r[-1]
    if len(r) == 1:
        return "ровно негативная" if a < 0 else "ровно позитивная"
    if a < 0 and b > 0:
        return "негатив → позитив"
    if a > 0 and b < 0:
        return "позитив → негатив"
    return "негатив с просветом" if a < 0 else "позитив с провалом"


def final_type(tones, advice_last):
    end, mean = tones[-1], np.mean(tones)
    if advice_last:
        return "совет читателю"
    if end > 0 and end - mean >= 1:
        return "поворот к позитиву"
    if end < 0 and mean - end >= 1:
        return "поворот к негативу"
    if end < 0:
        return "негатив до конца"
    if end > 0:
        return "позитивный итог"
    return "нейтральный итог"


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    m, se = x.mean(), x.std(ddof=1) / math.sqrt(len(x))
    return m, 1.96 * se


def ols_cluster(y, X, groups):
    """OLS с кластеризованными по группам ошибками (CR1): коэффициенты, ст. ошибки, p (норм. приближение)."""
    from scipy.stats import norm
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    G = pd.Series(groups).astype("category").cat.codes.values
    for g in np.unique(G):
        idx = G == g
        u = X[idx].T @ e[idx]
        meat += np.outer(u, u)
    n, k, m = len(y), X.shape[1], len(np.unique(G))
    V = (m / (m - 1)) * ((n - 1) / (n - k)) * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    p = 2 * (1 - norm.cdf(np.abs(beta / se)))
    return beta, se, p


def load():
    tone = {}
    for l in open(HERE / "data" / "sent_ens.jsonl", encoding="utf-8"):
        d = json.loads(l)
        tone[d["key"]] = d
    advice = {}
    for l in open(HERE / "data" / "markers.jsonl", encoding="utf-8"):
        d = json.loads(l)
        advice[d["key"]] = d.get("советы", 0) > 0
    meta = {}
    for l in open(HERE / "data" / "tabiturient_clean.jsonl", encoding="utf-8"):
        d = json.loads(l)
        meta[d["id"]] = {"source": "tabiturient", "vuz": d["vuz"], "year": int(d["date"][:4]),
                         "position": TAB_POS.get(d["status"]), "author_tone": d["author_sentiment"]}
    for l in open(HERE / "data" / "vk_labeled.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d.get("status") in POS_ORDER:
            meta[d["id"]] = {"source": "vk", "vuz": d["vuz"] or "сеть", "year": int(d["date"][:4]),
                             "position": d["status"], "author_tone": None}
    return tone, advice, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tone", default="tone", choices=["tone", "tone_thr"])
    a = ap.parse_args()
    tone, advice, meta = load()

    rows, segrows = [], []
    for l in open(HERE / "data" / "segments.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["method"] != "v4" or d["doc_id"] not in meta:
            continue
        segs = [(tone[key_of(s["text"])][a.tone], s["theme"], len(s["text"].split()), key_of(s["text"]))
                for s in d["segments"] if key_of(s["text"]) in tone]
        if not segs:
            continue
        t = [s[0] for s in segs]
        n = len(t)
        m = meta[d["doc_id"]]
        signs = [int(np.sign(x)) for x in t if x != 0]
        rows.append({
            "doc_id": d["doc_id"], **m, "n_seg": n, "n_words": sum(s[2] for s in segs),
            "mean": np.mean(t), "start": t[0], "end": t[-1], "end_minus_mean": t[-1] - np.mean(t),
            "min_pos": (int(np.argmin(t)) / (n - 1)) if n > 1 else np.nan,
            "max_pos": (int(np.argmax(t)) / (n - 1)) if n > 1 else np.nan,
            "sign_changes": sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1]),
            "type": traj_type(t), "final": final_type(t, advice.get(segs[-1][3], False)),
            "last_theme": segs[-1][1], "first_theme": segs[0][1],
        })
        for i, (x, th, nw, _) in enumerate(segs):
            segrows.append({"doc_id": d["doc_id"], "source": m["source"], "position": m["position"],
                            "i": i, "rel": i / (n - 1) if n > 1 else 0.5, "tone": x, "theme": th})
    df = pd.DataFrame(rows)
    sg = pd.DataFrame(segrows)
    df.to_csv(HERE / "data" / "doc_features.csv", index=False)

    L = []
    p = L.append
    tab = df[df.source == "tabiturient"]
    tab_long = tab[tab.n_seg >= 3]
    p(f"Тон: {a.tone}. Текстов: «Табитуриент» {len(tab)} (от 3 сегментов — {len(tab_long)}), "
      f"ВК со статусом {len(df[df.source == 'vk'])} (от 3 сегментов — {len(df[(df.source == 'vk') & (df.n_seg >= 3)])})")
    p(f"Сегментов на отзыв «Табитуриента»: медиана {tab.n_seg.median():.0f}, среднее {tab.n_seg.mean():.1f}")

    # ---------- RQ1
    p("\n=== RQ1. Траектории («Табитуриент», от 3 сегментов)")
    c = tab_long.type.value_counts()
    for t_ in TYPES:
        p(f"   {t_:22} {c.get(t_, 0):5}  {c.get(t_, 0) / len(tab_long):.0%}")
    p(f"   смен знака: медиана {tab_long.sign_changes.median():.0f}, среднее {tab_long.sign_changes.mean():.1f}; "
      f"без смен {np.mean(tab_long.sign_changes == 0):.0%}")
    m_, h_ = ci(tab_long.end_minus_mean)
    p(f"   финал минус среднее: {m_:+.2f} ± {h_:.2f}; первый сегмент минус среднее: "
      f"{(tab_long.start - tab_long['mean']).mean():+.2f}")
    p(f"   самый негативный сегмент — в среднем на позиции {tab_long.min_pos.mean():.2f}, самый позитивный — {tab_long.max_pos.mean():.2f}")
    p("\n   Средний тон по положению в тексте (5 частей):")
    tsg = sg[(sg.source == "tabiturient") & sg.doc_id.isin(tab_long.doc_id)].copy()
    tsg["bin"] = np.minimum((tsg.rel * 5).astype(int), 4)
    for b, grp in tsg.groupby("bin"):
        mm, hh = ci(grp.tone)
        p(f"     {b * 20:3d}–{b * 20 + 20:3d} %: {mm:+.2f} ± {hh:.2f}")

    p("\n=== RQ1. Финалы («Табитуриент», от 3 сегментов)")
    for k, v in tab_long.final.value_counts().items():
        p(f"   {k:20} {v:5}  {v / len(tab_long):.0%}")
    p("\n   Финал по тону, который поставил автор:")
    for at in ("negative", "neutral", "positive"):
        g = tab_long[tab_long.author_tone == at]
        top = g.final.value_counts(normalize=True)
        p(f"   {at:9} n={len(g):4}: среднее {g['mean'].mean():+.2f}, финал {g.end.mean():+.2f}; "
          + ", ".join(f"{k} {v:.0%}" for k, v in top.head(3).items()))

    p("\n=== RQ1. Объекты оценки (сегменты «Табитуриента»)")
    ts = sg[sg.source == "tabiturient"]
    th = ts.groupby("theme").tone.agg(["count", "mean"]).sort_values("count", ascending=False)
    first = tab_long.first_theme.value_counts(normalize=True)
    last = tab_long.last_theme.value_counts(normalize=True)
    p(f"   {'тема':24}{'сегм.':>7}{'доля':>7}{'тон':>7}{'в начале':>10}{'в финале':>10}")
    for theme, r in th.iterrows():
        p(f"   {theme:24}{int(r['count']):7}{r['count'] / len(ts):7.0%}{r['mean']:+7.2f}"
          f"{first.get(theme, 0):10.0%}{last.get(theme, 0):10.0%}")

    # ---------- RQ2
    p("\n=== RQ2. Позиции («Табитуриент», от 3 сегментов): среднее ± 95 % интервал")
    feats = [("mean", "средний тон"), ("start", "первый сегмент"), ("end", "последний сегмент"),
             ("end_minus_mean", "финал − среднее"), ("sign_changes", "смен знака"), ("min_pos", "положение минимума")]
    p(f"   {'позиция':12}{'n':>6}" + "".join(f"{lab:>22}" for _, lab in feats))
    for pos in POS_ORDER:
        g = tab_long[tab_long.position == pos]
        if len(g) < 2:
            continue
        p(f"   {pos:12}{len(g):6}" + "".join(f"{ci(g[f])[0]:+13.2f} ± {ci(g[f])[1]:4.2f}  " for f, _ in feats))
    p("\n   Типы траекторий по позициям (доли):")
    ct = pd.crosstab(tab_long.position, tab_long.type, normalize="index").reindex(index=[x for x in POS_ORDER if x in tab_long.position.values])
    p("   " + " " * 12 + "".join(f"{t_[:14]:>16}" for t_ in TYPES))
    for pos, r in ct.iterrows():
        p(f"   {pos:12}" + "".join(f"{r.get(t_, 0):16.0%}" for t_ in TYPES))
    from scipy.stats import chi2_contingency
    raw = pd.crosstab(tab_long[tab_long.position.isin(["студент", "выпускник", "отчисленный"])].position,
                      tab_long[tab_long.position.isin(["студент", "выпускник", "отчисленный"])].type)
    chi2, pv, dof, _ = chi2_contingency(raw)
    p(f"   χ² (студент / выпускник / отчисленный × тип): {chi2:.1f}, df={dof}, p={pv:.2g}")
    p("\n   Финалы по позициям (доли):")
    cf = pd.crosstab(tab_long.position, tab_long.final, normalize="index")
    cols = list(cf.columns)
    p("   " + " " * 12 + "".join(f"{c_[:16]:>18}" for c_ in cols))
    for pos in [x for x in POS_ORDER if x in cf.index]:
        p(f"   {pos:12}" + "".join(f"{cf.loc[pos, c_]:18.0%}" for c_ in cols))

    p("\n   Смешанные модели (случайный свободный член вуза; база — студент; контроль: log число слов, год; REML):")
    import warnings
    import statsmodels.formula.api as smf
    M = tab_long[tab_long.position.isin(["студент", "выпускник", "отчисленный"])].copy()
    M["log_words"] = np.log(M.n_words)
    M["year_c"] = M.year - 2020
    for f, lab in feats:
        d_ = M.dropna(subset=[f])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smf.mixedlm(f"{f} ~ C(position, Treatment('студент')) + log_words + year_c", d_, groups=d_["vuz"])
            fit = model.fit(reml=True)
            note = ""
            if not fit.converged:  # запасные оптимизаторы — только если основной не сошёлся
                fit = model.fit(reml=True, method=["powell", "nm"])
                note = " (основной оптимизатор не сошёлся; powell/nm)"
        b = {k.split("T.")[-1].rstrip("]"): (fit.params[k], fit.bse[k], fit.pvalues[k])
             for k in fit.params.index if "position" in k}
        var_v = float(fit.cov_re.iloc[0, 0])
        icc = var_v / (var_v + fit.scale)
        p(f"   {lab:20} выпускник {b['выпускник'][0]:+.2f} (ст.о. {b['выпускник'][1]:.2f}, p={b['выпускник'][2]:.3f}); "
          f"отчисленный {b['отчисленный'][0]:+.2f} (ст.о. {b['отчисленный'][1]:.2f}, p={b['отчисленный'][2]:.3f}); "
          f"ICC вуза {icc:.2f}{note}{'' if fit.converged else ' — НЕ СОШЛАСЬ'}")

    p("\n   Для сравнения — OLS, ошибки кластеризованы по вузу (CR1):")
    R = tab_long[tab_long.position.isin(["студент", "выпускник", "отчисленный"])].copy()
    X = np.column_stack([np.ones(len(R)), (R.position == "выпускник").astype(float), (R.position == "отчисленный").astype(float),
                         np.log(R.n_words), R.year - 2020])
    for f, lab in feats:
        ok = R[f].notna().values
        b, se, pv = ols_cluster(R[f].values[ok], X[ok], R.vuz.values[ok])
        p(f"   {lab:20} выпускник {b[1]:+.2f} (ст.о. {se[1]:.2f}, p={pv[1]:.3f}); "
          f"отчисленный {b[2]:+.2f} (ст.о. {se[2]:.2f}, p={pv[2]:.3f}); вузов {R.vuz.nunique()}")

    p("\n   Объекты по позициям: доля сегментов темы и её средний тон (студент / выпускник / отчисленный)")
    ps = ts[ts.position.isin(["студент", "выпускник", "отчисленный"])]
    share = pd.crosstab(ps.theme, ps.position, normalize="columns")
    mt = ps.groupby(["theme", "position"]).tone.mean().unstack()
    for theme in th.index:
        p(f"   {theme:24}" + "  ".join(f"{share.loc[theme, q]:4.0%} {mt.loc[theme, q]:+.2f}" for q in ("студент", "выпускник", "отчисленный")))

    p("\n=== Абитуриенты во ВКонтакте (посты со статусом)")
    vk = df[df.source == "vk"]
    for pos in POS_ORDER:
        g = vk[vk.position == pos]
        if len(g):
            p(f"   {pos:12} n={len(g):5}, сегментов в среднем {g.n_seg.mean():.1f}, средний тон {g['mean'].mean():+.2f}, "
              f"доля постов с негативом {np.mean(g['mean'] < 0):.0%}")
    vs = sg[(sg.source == "vk") & (sg.position == "абитуриент")]
    vth = vs.groupby("theme").tone.agg(["count", "mean"]).sort_values("count", ascending=False).head(6)
    p("   темы абитуриентов ВК: " + "; ".join(f"{k} {int(r['count'])} ({r['mean']:+.2f})" for k, r in vth.iterrows()))

    text = "\n".join(L)
    (HERE / "data" / f"rq12_report{'' if a.tone == 'tone' else '_thr'}.txt").write_text(text, encoding="utf-8")
    print(text)
    if a.tone == "tone":
        figures(tab_long, tsg, ts, th)


def figures(tab_long, tsg, ts, th):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})
    colors = {"студент": "#2a78d6", "выпускник": "#0ca30c", "отчисленный": "#d03b3b"}
    fig, ax = plt.subplots(figsize=(5.5, 2.8), dpi=300)
    for pos, col in colors.items():
        g = tsg[tsg.position == pos]
        stats = g.groupby("bin").tone.agg(["mean", "std", "count"])
        h = 1.96 * stats["std"] / np.sqrt(stats["count"])
        x = (stats.index + 0.5) * 20
        n_docs = tab_long[tab_long.position == pos].shape[0]
        ax.plot(x, stats["mean"], "-o", color=col, ms=3, lw=1.4, label=f"{pos} / {POS_EN[pos]} (n={n_docs})")
        ax.fill_between(x, stats["mean"] - h, stats["mean"] + h, color=col, alpha=0.15, lw=0)
    ax.axhline(0, color="#898781", lw=0.6)
    ax.set_xlabel("Положение в тексте, % / Position in text, %")
    ax.set_ylabel("Средний тон / Mean tone")
    ax.set_xticks([10, 30, 50, 70, 90])
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "article" / "fig1_trajectories.png")

    THEME_EN = {"Учебная программа": "curriculum", "Преподаватели": "teachers", "Нагрузка и оценки": "workload & grades",
                "Инфраструктура": "infrastructure", "Общежитие": "dormitory", "Поступление и ожидания": "admission & expectations",
                "Студенты и атмосфера": "students & atmosphere", "Деканат и бюрократия": "dean's office", "Деньги": "money",
                "Внеучебная жизнь": "extracurricular", "Карьера": "career", "Итог и рекомендация": "summary & advice"}
    top = [t for t in th.index if t != "Прочее"][:10]
    fig, ax = plt.subplots(figsize=(5.5, 3.4), dpi=300)
    ps = ts[ts.position.isin(colors)]
    mt = ps.groupby(["theme", "position"]).tone.mean().unstack().reindex(top)
    y = np.arange(len(top))
    for k, (pos, col) in enumerate(colors.items()):
        ax.barh(y + (k - 1) * 0.27, mt[pos], height=0.27, color=col, label=f"{pos} / {POS_EN[pos]}")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{t} / {THEME_EN[t]}" for t in top], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="#898781", lw=0.6)
    ax.set_xlabel("Средний тон сегментов / Mean segment tone")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(HERE / "article" / "fig2_objects.png")


if __name__ == "__main__":
    main()

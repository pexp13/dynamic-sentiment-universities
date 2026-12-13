"""RQ3–RQ4: языковые маркеры позиции по позициям авторов, в точках поворота траектории и на двух площадках.

Сегменты — v4, тон — data/sent_ens.jsonl (tone), маркеры — data/markers.jsonl (счётчики групп + n_words на сегмент).
Частоты — на 1000 слов.

RQ3a. Маркеры по позициям («Табитуриент», студент / выпускник / отчисленный): частота группы в тексте ~ позиция
      + log длины + год, смешанная модель со случайным свободным членом вуза (REML); доля «мы» среди «мы» + «они».
RQ3b. Точки поворота: сегмент, на котором знак оценки меняется относительно предыдущего ненейтрального
      сегмента; отдельно повороты к негативу и к позитиву. Сравнение частот маркеров в сегментах-поворотах и
      прочих сегментах тех же отзывов; 95 % интервалы отношения частот — бутстреп по отзывам.
RQ4.  Студенты на «Табитуриенте» против студентов во «ВКонтакте» (все посты со статусом и только оценочные —
      есть хотя бы один ненейтральный сегмент): частоты маркеров, тон, объекты; регрессия частоты на площадку
      с контролем log длины, ошибки кластеризованы по вузу.

Выход: data/rq34_report.txt, article/fig3_markers.png
Запуск: python analyze_rq34.py
"""
import json
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

from analyze_rq12 import TAB_POS, ols_cluster
from sentiment import key_of
from vkapi import HERE

GROUPS = ["мы", "они", "вы", "я", "свои_слова", "офиц_слова", "чужие_слова", "личный_опыт",
          "хеджи", "интенсификаторы", "советы", "мат", "восклицания", "капс", "смайлы"]
LABEL = {"мы": "мы / у нас", "они": "они / у них", "вы": "вы / вам", "я": "я", "свои_слова": "лексика группы",
         "офиц_слова": "офиц. лексика", "чужие_слова": "чужие слова", "личный_опыт": "личный опыт",
         "хеджи": "хеджи", "интенсификаторы": "интенсификаторы", "советы": "советы", "мат": "обсценная",
         "восклицания": "«!!!»", "капс": "капс", "смайлы": "«)))»"}
EN = {"мы": "we", "они": "they", "вы": "you", "я": "I", "свои_слова": "in-group words", "офиц_слова": "official words",
      "чужие_слова": "hearsay", "личный_опыт": "own experience", "хеджи": "hedges", "интенсификаторы": "intensifiers",
      "советы": "advice", "мат": "obscene", "восклицания": "«!!!»", "капс": "caps", "смайлы": "«)))»"}
rng = np.random.default_rng(42)


def load():
    tone = {json.loads(l)["key"]: json.loads(l)["tone"] for l in open(HERE / "data" / "sent_ens.jsonl", encoding="utf-8")}
    mk = {}
    for l in open(HERE / "data" / "markers.jsonl", encoding="utf-8"):
        d = json.loads(l)
        mk[d["key"]] = d
    meta = {}
    for l in open(HERE / "data" / "tabiturient_clean.jsonl", encoding="utf-8"):
        d = json.loads(l)
        meta[d["id"]] = ("tabiturient", TAB_POS.get(d["status"]), d["vuz"], int(d["date"][:4]))
    for l in open(HERE / "data" / "vk_labeled.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d.get("status") in ("абитуриент", "студент", "выпускник", "отчисленный"):
            meta[d["id"]] = ("vk", d["status"], d["vuz"] or "сеть", int(d["date"][:4]))
    return tone, mk, meta


def main():
    tone, mk, meta = load()
    seg_rows = []
    for l in open(HERE / "data" / "segments.jsonl", encoding="utf-8"):
        d = json.loads(l)
        if d["method"] != "v4" or d["doc_id"] not in meta:
            continue
        src, pos, vuz, year = meta[d["doc_id"]]
        prev_sign = 0
        segs = [s for s in d["segments"] if key_of(s["text"]) in tone and key_of(s["text"]) in mk]
        for i, s in enumerate(segs):
            k = key_of(s["text"])
            t = tone[k]
            sg = int(np.sign(t))
            turn = ""
            if sg != 0:
                if prev_sign != 0 and sg != prev_sign:
                    turn = "к позитиву" if sg > 0 else "к негативу"
                prev_sign = sg
            row = {"doc_id": d["doc_id"], "source": src, "position": pos, "vuz": vuz, "year": year, "i": i,
                   "last": i == len(segs) - 1, "tone": t, "turn": turn, "theme": s["theme"], "n_words": mk[k]["n_words"]}
            row.update({g: mk[k].get(g, 0) for g in GROUPS})
            seg_rows.append(row)
    sg = pd.DataFrame(seg_rows)
    doc = sg.groupby("doc_id").agg({**{g: "sum" for g in GROUPS + ["n_words"]}, "source": "first", "position": "first",
                                     "vuz": "first", "year": "first", "tone": "mean", "i": "count"}).rename(columns={"i": "n_seg"})
    doc = doc[doc.n_words >= 20]
    for g in GROUPS:
        doc[f"r_{g}"] = doc[g] / doc.n_words * 1000

    L = []
    p = L.append
    p("Частоты — на 1000 слов; сегменты v4; тон — регрессия по двум моделям.")

    # ---------- RQ3a
    tab = doc[(doc.source == "tabiturient") & doc.position.isin(["студент", "выпускник", "отчисленный"])].copy()
    p(f"\n=== RQ3a. Маркеры по позициям («Табитуриент»: студенты {sum(tab.position == 'студент')}, "
      f"выпускники {sum(tab.position == 'выпускник')}, отчисленные {sum(tab.position == 'отчисленный')})")
    p(f"   {'группа':18}{'студент':>10}{'выпускник':>11}{'отчисл.':>10}   смешанная модель (база — студент)")
    import statsmodels.formula.api as smf
    tab["log_words"] = np.log(tab.n_words)
    tab["year_c"] = tab.year - 2020
    rq3a = {}
    for g in GROUPS:
        means = tab.groupby("position")[f"r_{g}"].mean()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = smf.mixedlm(f"r_{g} ~ C(position, Treatment('студент')) + log_words + year_c", tab, groups=tab["vuz"])
            fit = m.fit(reml=True)
            if not fit.converged:
                fit = m.fit(reml=True, method=["powell", "nm"])
        co = {k.split("T.")[-1].rstrip("]"): (fit.params[k], fit.pvalues[k]) for k in fit.params.index if "position" in k}
        rq3a[g] = (means, co)
        star = lambda pv: "***" if pv < .001 else "**" if pv < .01 else "*" if pv < .05 else ""
        p(f"   {LABEL[g]:18}{means['студент']:10.2f}{means['выпускник']:11.2f}{means['отчисленный']:10.2f}   "
          f"вып. {co['выпускник'][0]:+.2f}{star(co['выпускник'][1]):3} (p={co['выпускник'][1]:.3f})  "
          f"отч. {co['отчисленный'][0]:+.2f}{star(co['отчисленный'][1]):3} (p={co['отчисленный'][1]:.3f})")
    p("   Доля «мы» среди «мы» + «они» (по сумме за позицию): " + ", ".join(
        f"{pos} {tab[tab.position == pos]['мы'].sum() / max(1, tab[tab.position == pos][['мы', 'они']].sum().sum()):.2f}"
        for pos in ("студент", "выпускник", "отчисленный")))
    p("   Доля «препод…» среди своих + официальных слов: " + ", ".join(
        f"{pos} {tab[tab.position == pos]['свои_слова'].sum() / max(1, tab[tab.position == pos][['свои_слова', 'офиц_слова']].sum().sum()):.2f}"
        for pos in ("студент", "выпускник", "отчисленный")))

    # ---------- RQ3b
    ts = sg[(sg.source == "tabiturient")]
    p(f"\n=== RQ3b. Точки поворота («Табитуриент»): сегментов-поворотов {sum(ts.turn != '')} "
      f"(к позитиву {sum(ts.turn == 'к позитиву')}, к негативу {sum(ts.turn == 'к негативу')}) из {len(ts)}")
    # суммы по отзывам для каждой категории сегментов → быстрый бутстреп по отзывам
    ts = ts.assign(cat=np.where(ts.turn == "к негативу", "поворот к негативу",
                       np.where(ts.turn == "к позитиву", "поворот к позитиву",
                                np.where(ts["last"], "финальный сегмент", "прочие"))))
    cats = ["поворот к негативу", "поворот к позитиву", "финальный сегмент", "прочие"]
    agg = ts.groupby(["doc_id", "cat"])[GROUPS + ["n_words"]].sum()
    doc_ids = ts.doc_id.unique()
    A = {c: agg.xs(c, level="cat").reindex(doc_ids).fillna(0).values for c in cats}  # отзыв × (группы + слова)
    idx = [rng.integers(0, len(doc_ids), len(doc_ids)) for _ in range(1000)]

    def rate(M):
        return M[:, :-1].sum(0) / max(1, M[:, -1].sum()) * 1000

    contrasts = cats[:3]
    base = rate(A["прочие"])
    p(f"   {'группа':18}{'прочие':>8}" + "".join(f"{c:>30}" for c in contrasts))
    rq3b = {}
    boot_ratio = {c: np.array([rate(A[c][i]) / np.where(rate(A["прочие"][i]) > 0, rate(A["прочие"][i]), np.nan) for i in idx]) for c in contrasts}
    for gi, g in enumerate(GROUPS):
        cells = []
        for c in contrasts:
            ra = rate(A[c])[gi]
            rr = ra / base[gi] if base[gi] else np.nan
            lo, hi = np.nanpercentile(boot_ratio[c][:, gi], [2.5, 97.5])
            rq3b[(g, c)] = (ra, rr, lo, hi)
            sig = "*" if (lo > 1 or hi < 1) else " "
            cells.append(f"{ra:7.2f} (×{rr:4.2f} [{lo:4.2f}–{hi:4.2f}]){sig}")
        p(f"   {LABEL[g]:18}{base[gi]:8.2f}" + "".join(f"{c:>30}" for c in cells))
    p("   (* — 95 % интервал отношения частот не включает 1; бутстреп по отзывам, 1000 повторов)")

    # ---------- RQ4
    vk_st = doc[(doc.source == "vk") & (doc.position == "студент")]
    vk_eval_ids = set(sg[(sg.source == "vk") & (sg.tone != 0)].doc_id)
    vk_eval = vk_st[vk_st.index.isin(vk_eval_ids)]
    tab_st = doc[(doc.source == "tabiturient") & (doc.position == "студент")]
    p(f"\n=== RQ4. Студенты на двух площадках: «Табитуриент» {len(tab_st)}, ВК {len(vk_st)} (оценочных {len(vk_eval)})")
    p(f"   длина, слов (медиана): {tab_st.n_words.median():.0f} / {vk_st.n_words.median():.0f} / {vk_eval.n_words.median():.0f}; "
      f"средний тон: {tab_st.tone.mean():+.2f} / {vk_st.tone.mean():+.2f} / {vk_eval.tone.mean():+.2f}")
    p(f"   {'группа':18}{'Табитур.':>10}{'ВК все':>9}{'ВК оцен.':>10}   ВК оценочные vs Табитуриент (OLS, log длины, кластеры по вузу)")
    both = pd.concat([tab_st.assign(vk=0), vk_eval.assign(vk=1)])
    rq4 = {}
    for g in GROUPS:
        if g == "смайлы":
            pass
        X = np.column_stack([np.ones(len(both)), both.vk.values, np.log(both.n_words.values)])
        b, se, pv = ols_cluster(both[f"r_{g}"].values, X, both.vuz.values)
        rq4[g] = (tab_st[f"r_{g}"].mean(), vk_st[f"r_{g}"].mean(), vk_eval[f"r_{g}"].mean(), b[1], pv[1])
        p(f"   {LABEL[g]:18}{rq4[g][0]:10.2f}{rq4[g][1]:9.2f}{rq4[g][2]:10.2f}   {b[1]:+.2f} (p={pv[1]:.3f})")
    p("   Доля «мы» среди «мы» + «они»: Табитуриент "
      f"{tab_st['мы'].sum() / max(1, tab_st[['мы', 'они']].sum().sum()):.2f}, ВК оценочные "
      f"{vk_eval['мы'].sum() / max(1, vk_eval[['мы', 'они']].sum().sum()):.2f}")
    p("   Темы сегментов (доля): " + "; ".join(
        f"{th}: {v1:.0%} / {v2:.0%}" for th, v1, v2 in [
            (th, (sg[(sg.source == 'tabiturient') & (sg.position == 'студент')].theme == th).mean(),
             (sg[(sg.source == 'vk') & (sg.position == 'студент') & sg.doc_id.isin(vk_eval.index)].theme == th).mean())
            for th in ["Учебная программа", "Преподаватели", "Нагрузка и оценки", "Общежитие", "Студенты и атмосфера", "Деканат и бюрократия"]]))

    text = "\n".join(L)
    (HERE / "data" / "rq34_report.txt").write_text(text, encoding="utf-8")
    print(text)
    figure(rq3a, rq3b)


def figure(rq3a, rq3b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9})
    groups = ["мы", "они", "вы", "я", "свои_слова", "офиц_слова", "чужие_слова", "личный_опыт", "хеджи", "интенсификаторы", "советы"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6), dpi=300)
    y = np.arange(len(groups))
    for k, (cname, col) in enumerate((("поворот к негативу", "#d03b3b"), ("поворот к позитиву", "#0ca30c"), ("финальный сегмент", "#2a78d6"))):
        rr = np.array([rq3b[(g, cname)][1] for g in groups])
        lo = np.array([rq3b[(g, cname)][2] for g in groups])
        hi = np.array([rq3b[(g, cname)][3] for g in groups])
        en = {"поворот к негативу": "turn to negative", "поворот к позитиву": "turn to positive", "финальный сегмент": "final segment"}[cname]
        ax.errorbar(rr, y + (k - 1) * 0.25, xerr=[rr - lo, hi - rr], fmt="o", ms=3.5, color=col, lw=1, capsize=0,
                    label=f"{cname} / {en}")
    ax.axvline(1, color="#898781", lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0,25", "0,5", "1", "2", "4"])
    ax.set_yticks(y)
    ax.set_yticklabels([f"{LABEL[g]} / {EN[g]}" for g in groups], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Частота относительно прочих сегментов (лог. шкала)\nRate ratio vs other segments (log scale)")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.minorticks_off()
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(HERE / "article" / "fig3_markers.png")


if __name__ == "__main__":
    main()

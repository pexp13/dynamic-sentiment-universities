"""Сравнивает ручную проверку (validation.json из validate.html) с автоматикой.

Считает:
- тон сегментов: точность и macro-F1 моделей rubert и nlpjs против человека
  (сегменты «смешанный» считаются отдельно и в метрики не входят), матрицы ошибок;
- границы v4: доля сегментов, которые надо склеить с предыдущим или разрезать;
- темы: доля совпадений автоматической темы с исправленной;
- маркеры: точность по группам (1 − доля помеченных как ложные);
- тексты: распределение типов финала по статусам; для ВК — жанр и точность статуса.

Вход:  validation.json (в папке article-research), validate.html (данные выборки),
       data/sent_rubert.jsonl, data/sent_nlpjs.jsonl
Выход: отчёт в консоль и data/validation_report.txt
Запуск: python score_validation.py [путь к validation.json]
"""
import json
import re
import sys
from collections import Counter, defaultdict

from sentiment import key_of
from vkapi import HERE

LABELS = ["negative", "neutral", "positive"]
# ручная шкала −2…+2 (+ «смешанный») → три класса моделей и число
TONE3 = {"neg2": "negative", "neg1": "negative", "neu": "neutral", "pos1": "positive", "pos2": "positive",
         "mixed": "mixed", "negative": "negative", "neutral": "neutral", "positive": "positive"}
TONE_NUM = {"neg2": -2, "neg1": -1, "neu": 0, "pos1": 1, "pos2": 2}


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=v.__getitem__)
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx) ** 2 for a in rx) ** .5
    sy = sum((b - my) ** 2 for b in ry) ** .5
    return cov / (sx * sy) if sx and sy else 0.0


def load_page_docs():
    html = (HERE / "validate.html").read_text(encoding="utf-8")
    payload = re.search(r"const D = (\{.*?\});\n", html, re.S).group(1)
    return {d["id"]: d for d in json.loads(payload.replace("<\\/", "</"))["docs"]}


def load_preds(name):
    out = {}
    for line in open(HERE / "data" / f"sent_{name}.jsonl", encoding="utf-8"):
        d = json.loads(line)
        out[d["key"]] = d
    return out


def score_of(pred):
    """Непрерывная оценка модели: P(pos) − P(neg) у rubert, comparative у nlp.js."""
    return pred["positive"] - pred["negative"] if "positive" in pred else pred.get("comparative", 0)


def f1_report(pairs):
    """pairs: [(gold, pred)] → (accuracy, macro-F1, confusion)."""
    acc = sum(g == p for g, p in pairs) / len(pairs)
    f1s = []
    for c in LABELS:
        tp = sum(g == c and p == c for g, p in pairs)
        fp = sum(g != c and p == c for g, p in pairs)
        fn = sum(g == c and p != c for g, p in pairs)
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0)
    conf = Counter(pairs)
    return acc, sum(f1s) / len(f1s), conf


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else HERE / "validation.json"
    ann = json.load(open(path, encoding="utf-8"))["docs"]
    page = load_page_docs()
    preds = {m: load_preds(m) for m in ("rubert", "nlpjs")}
    lines = []

    def p(s=""):
        lines.append(s)

    done = [d for d in ann if d.get("done")]
    p(f"Размечено полностью: {len(done)} из {len(ann)} текстов")
    rows = [d for d in ann if any(s.get("tone") for s in d["segs"])]

    # --- тон ---
    pairs = defaultdict(lambda: defaultdict(list))   # model → source → [(gold, pred)]
    scale = defaultdict(lambda: defaultdict(list))   # model → source → [(балл человека, оценка модели)]
    gold_dist, mixed = Counter(), Counter()
    for d in rows:
        for seg, s in zip(page[d["id"]]["segs"], d["segs"]):
            if not s.get("tone"):
                continue
            gold_dist[(d["source"], s["tone"])] += 1
            if s["tone"] == "mixed":
                mixed[d["source"]] += 1
                continue
            k = key_of(seg["t"])
            for m in preds:
                for src in (d["source"], "все"):
                    pairs[m][src].append((TONE3[s["tone"]], preds[m][k]["label"]))
                    if s["tone"] in TONE_NUM:
                        scale[m][src].append((TONE_NUM[s["tone"]], score_of(preds[m][k])))
    p("\nТон по ручной разметке: " + ", ".join(f"{s}/{t} {n}" for (s, t), n in sorted(gold_dist.items())))
    for m in preds:
        for src in ("все", "tabiturient", "vk"):
            pr = pairs[m][src]
            if not pr:
                continue
            acc, f1, conf = f1_report(pr)
            sc = scale[m][src]
            rho = spearman([a for a, _ in sc], [b for _, b in sc]) if len(sc) > 2 else float("nan")
            p(f"\n{m} · {src}: n={len(pr)}, точность {acc:.2f}, macro-F1 {f1:.2f}, "
              f"Спирмен со шкалой −2…+2 {rho:.2f}")
            p("   человек \\ модель " + "".join(f"{c[:4]:>7}" for c in LABELS))
            for g in LABELS:
                p(f"   {g:18}" + "".join(f"{conf[(g, c)]:>7}" for c in LABELS))

    # --- границы и темы ---
    n_seg = merge = split = theme_ok = 0
    for d in rows:
        for seg, s in zip(page[d["id"]]["segs"], d["segs"]):
            if not s.get("tone"):
                continue
            n_seg += 1
            merge += bool(s.get("merge"))
            split += bool(s.get("split"))
            theme_ok += s.get("theme") == seg["theme"]
    if n_seg:
        p(f"\nГраницы v4: склеить с предыдущим {merge / n_seg:.0%}, разрезать {split / n_seg:.0%} (из {n_seg} сегм.)")
        p(f"Темы: автоматическая тема верна в {theme_ok / n_seg:.0%}")

    # --- маркеры ---
    total, false = Counter(), Counter()
    for d in rows:
        for seg, s in zip(page[d["id"]]["segs"], d["segs"]):
            if not s.get("tone"):
                continue
            for k, m in enumerate(seg["m"]):
                total[m[2]] += 1
                false[m[2]] += k in s.get("off", [])
    p("\nТочность маркеров (1 − доля ложных):")
    for g, n in total.most_common():
        p(f"   {g:16} {1 - false[g] / n:.2f}  (n={n})")

    # --- тексты ---
    clos = defaultdict(Counter)
    for d in done:
        clos[(d["source"], d["status"] or "без статуса")][d["closing"]] += 1
    p("\nФинал текста по статусам:")
    for key, c in sorted(clos.items()):
        p(f"   {key[0]} · {key[1]}: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    vk = [d for d in done if d["source"] == "vk"]
    if vk:
        p("\nВК, жанр: " + ", ".join(f"{k} {v}" for k, v in Counter(d["genre"] for d in vk).most_common()))
        st = [d for d in vk if d["status"]]
        if st:
            p(f"ВК, статус верен: {sum(d['statusOk'] for d in st)} из {len(st)}")

    text = "\n".join(lines)
    (HERE / "data" / "validation_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

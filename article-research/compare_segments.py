"""Сравнивает ручную сегментацию отзывов УрФУ (segments/annotator.html) с методами v1–v6.

Ручная разметка — резервная копия разметчика (кнопка «Резервная копия» →
annotator_backup.json): границы в символах, тон и объект у каждого сегмента.
В расчёт идут только отзывы с галочкой «готово».

Считает:
- границы: Pk и WindowDiff по словам (k = половина средней длины ручного
  сегмента в отзыве, меньше — лучше), P/R/F1 границ по предложениям —
  точное совпадение и с допуском ±1 предложение, среднее число сегментов;
- тон по словам: доля слов, где тон сегмента метода совпал с ручным тоном
  слова (слова в «смешанных» сегментах не считаются). Для v3 — тон LLM,
  для всех методов и ручных сегментов — rubert-tiny2. Строка «ручные» отделяет
  ошибку модели от ошибки сегментации;
- rubert на ручных сегментах против человека: точность, macro-F1, матрица,
  Спирмен между ручным баллом −2…+2 и P(pos) − P(neg).

Ручная шкала −2…+2 сводится к трём классам: ±1 и ±2 → позитив/негатив.

Вход:  annotator_backup.json (путь аргументом; по умолчанию ищется в
       article-research, segments и «Загрузках»), ../segments/segments_v*.csv,
       ../tabiturient_parser/urfu_reviews.csv
Выход: отчёт в консоль и data/segmentation_report.txt
Запуск: python compare_segments.py [путь к annotator_backup.json | pre]
       pre — эталоном служит предразметка LLM (../segments/pre_annotation_llm.json,
       все 84 отзыва; выборочно проверена автором: 8 отзывов без правок)
"""
import csv
import json
import os
import re
import sys
from pathlib import Path

from razdel import sentenize

from score_validation import LABELS, TONE3, TONE_NUM, f1_report, spearman
from vkapi import HERE

ROOT = HERE.parent
SEG_DIR = ROOT / "segments"
METHODS = {
    "v1 абзацы": "segments_v1_paragraphs.csv",
    "v2 предложения": "segments_v2_razdel.csv",
    "v3 LLM": "segments_v3_llm.csv",
    "v4 TextTiling": "segments_v4_texttiling.csv",
    "v5 C99": "segments_v5_c99.csv",
    "v6 ruBERT": "segments_v6_crossseg.csv",
    "v3 API": "segments_v3api.csv",  # пилот segment_llm.py; есть не у всех отзывов
}
LLM_TONED = {"v3 LLM", "v3 API"}
RUBERT = "seara/rubert-tiny2-russian-sentiment"
PAR_RE = re.compile(r"\n\s*\n")


def find_backup():
    if len(sys.argv) > 1 and sys.argv[1] == "pre":
        return SEG_DIR / "pre_annotation_llm.json"
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    for p in (HERE / "annotator_backup.json", SEG_DIR / "annotator_backup.json",
              Path.home() / "Downloads" / "annotator_backup.json"):
        if p.exists():
            return p
    sys.exit("Нет annotator_backup.json: нажми «Резервная копия» в разметчике и положи файл в article-research")


def sentence_starts(text):
    """Начала предложений razdel внутри абзацев — те же единицы, что в разметчике."""
    starts, pos, paragraphs = [], 0, []
    for m in PAR_RE.finditer(text):
        paragraphs.append((pos, m.start()))
        pos = m.end()
    paragraphs.append((pos, len(text)))
    for pstart, pend in paragraphs:
        for s in sentenize(text[pstart:pend]):
            if s.text.strip():
                starts.append(pstart + s.start)
    return starts


def method_segments(path, texts):
    """review_id → [(start, end, tone)] по символам: seg_text ищется в тексте подряд."""
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        rid, t = r["review_id"], r["seg_text"].strip()
        if rid not in texts:
            continue
        segs = out.setdefault(rid, [])
        cur = segs[-1][1] if segs else 0
        s = texts[rid].index(t, cur)
        segs.append((s, s + len(t), r.get("tone") or None))
    return out


def human_segments(state, text):
    starts = [0] + sorted(b for b in state["bounds"] if 0 < b < len(text))
    ends = starts[1:] + [len(text)]
    return [(s, e, (state["attrs"].get(str(s)) or {}).get("tone")) for s, e in zip(starts, ends)]


def word_starts(text):
    return [m.start() for m in re.finditer(r"\S+", text)]


def to_index(offsets, positions):
    """Смещение границы → номер первой позиции (слова/предложения) не левее неё; ближайшее для предложений."""
    out = set()
    for o in offsets:
        i = min(range(len(positions)), key=lambda j: abs(positions[j] - o))
        if 0 < i < len(positions):
            out.add(i)
    return out


def pk_wd(ref, hyp, n, k):
    """ref, hyp — множества индексов слов, с которых начинается сегмент (кроме 0)."""
    def cnt(b, i):
        return sum(1 for x in b if i < x <= i + k)
    pk = wd = 0
    m = n - k
    for i in range(m):
        r, h = cnt(ref, i), cnt(hyp, i)
        pk += (r > 0) != (h > 0)
        wd += r != h
    return pk / m, wd / m


def boundary_prf(ref, hyp, tol):
    used, tp = set(), 0
    for h in sorted(hyp):
        cand = [r for r in ref if abs(r - h) <= tol and r not in used]
        if cand:
            used.add(min(cand, key=lambda r: abs(r - h)))
            tp += 1
    p = tp / len(hyp) if hyp else 0
    r = tp / len(ref) if ref else 0
    return p, r, 2 * p * r / (p + r) if p + r else 0


def rubert_labels(texts):
    """текст → (метка, P(pos) − P(neg))."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(RUBERT)
    model = AutoModelForSequenceClassification.from_pretrained(RUBERT).eval()
    texts = sorted(set(texts), key=len)
    out = {}
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = texts[i:i + 32]
            enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            lab = {v: k for k, v in model.config.id2label.items()}
            for t, pr in zip(batch, model(**enc).logits.softmax(-1).tolist()):
                j = max(range(len(pr)), key=pr.__getitem__)
                out[t] = (model.config.id2label[j], pr[lab["positive"]] - pr[lab["negative"]])
    return out


def word_tones(segs, wpos):
    """Тон сегмента для каждого слова."""
    tones, k = [], 0
    for w in wpos:
        while k + 1 < len(segs) and w >= segs[k + 1][0]:
            k += 1
        tones.append(segs[k][2])
    return tones


def main():
    backup = find_backup()
    state = json.load(open(backup, encoding="utf-8"))
    if backup.name == "pre_annotation_llm.json":
        state = {rid: {**s, "done": True} for rid, s in state.items()}
    texts = {r["id"]: r["text"] for r in csv.DictReader(
        open(ROOT / "tabiturient_parser" / "urfu_reviews.csv", encoding="utf-8-sig"))}
    done = [rid for rid, s in state.items() if s.get("done") and rid in texts]
    if not done:
        sys.exit(f"В {backup} нет отзывов с галочкой «готово»")
    texts = {rid: texts[rid] for rid in done}
    segs = {"ручные": {rid: human_segments(state[rid], texts[rid]) for rid in done}}
    for name, f in METHODS.items():
        if (SEG_DIR / f).exists():
            segs[name] = method_segments(SEG_DIR / f, texts)
    methods = [m for m in METHODS if m in segs]
    covered = {m: [rid for rid in done if rid in segs[m]] for m in methods}

    lines = []
    p = lines.append
    n_words = sum(len(word_starts(t)) for t in texts.values())
    p(f"Ручная разметка: {backup.name}, готовых отзывов {len(done)}, слов {n_words}, "
      f"ручных сегментов {sum(len(s) for s in segs['ручные'].values())}")

    # --- границы ---
    p("\nГраницы (среднее по отзывам; Pk/WD — меньше лучше, F1 — больше лучше)")
    p(f"   {'метод':16}{'сегм/отз':>9}{'Pk':>7}{'WD':>7}{'F1 точн':>9}{'F1 ±1':>8}{'отзывов':>9}")
    for name in methods:
        if not covered[name]:
            continue
        agg = [0.0] * 5
        for rid in covered[name]:
            T, wpos, spos = texts[rid], word_starts(texts[rid]), sentence_starts(texts[rid])
            ref_off = [s for s, _, _ in segs["ручные"][rid][1:]]
            hyp_off = [s for s, _, _ in segs[name][rid][1:]]
            ref_w, hyp_w = to_index(ref_off, wpos), to_index(hyp_off, wpos)
            k = max(2, round(len(wpos) / (len(ref_w) + 1) / 2))
            pk, wd = pk_wd(ref_w, hyp_w, len(wpos), k)
            ref_s, hyp_s = to_index(ref_off, spos), to_index(hyp_off, spos)
            for i, v in enumerate((len(segs[name][rid]), pk, wd,
                                   boundary_prf(ref_s, hyp_s, 0)[2], boundary_prf(ref_s, hyp_s, 1)[2])):
                agg[i] += v
        a = [v / len(covered[name]) for v in agg]
        p(f"   {name:16}{a[0]:>9.1f}{a[1]:>7.2f}{a[2]:>7.2f}{a[3]:>9.2f}{a[4]:>8.2f}{len(covered[name]):>9}")
    p(f"   {'ручные':16}{sum(len(s) for s in segs['ручные'].values()) / len(done):>9.1f}")

    # --- тон ---
    seg_texts = [texts[rid][s:e].strip() for d in segs.values() for rid in done if rid in d for s, e, _ in d[rid]]
    rub = rubert_labels([t for t in seg_texts if t])

    p("\nТон по словам: совпадение с ручным тоном (без «смешанных» слов)")
    gold_words = {rid: [TONE3.get(t) for t in word_tones(segs["ручные"][rid], word_starts(texts[rid]))]
                  for rid in done}
    raw_words = {rid: word_tones(segs["ручные"][rid], word_starts(texts[rid])) for rid in done}
    for name in ["ручные"] + methods:
        rids = done if name == "ручные" else covered[name]
        variants = [("rubert", lambda s, e, t, rid: rub.get(texts[rid][s:e].strip(), (None,))[0])]
        if name in LLM_TONED:
            variants.append(("LLM", lambda s, e, t, rid: TONE3.get(t, t)))
        for model, label in variants:
            ok = n = 0
            for rid in rids:
                pred = word_tones([(s, e, label(s, e, t, rid)) for s, e, t in segs[name][rid]],
                                  word_starts(texts[rid]))
                for g, h in zip(gold_words[rid], pred):
                    if g and g != "mixed":
                        n += 1
                        ok += g == h
            if n:
                p(f"   {name:16}{model:8}{ok / n:.2f}  (слов {n})")
        if name == "v3 API":
            # полная шкала −2…+2: точное совпадение и Спирмен по словам
            g5, h5 = [], []
            for rid in rids:
                pred = word_tones(segs[name][rid], word_starts(texts[rid]))
                for g, h in zip(raw_words[rid], pred):
                    if g in TONE_NUM and h in TONE_NUM:
                        g5.append(TONE_NUM[g])
                        h5.append(TONE_NUM[h])
            if g5:
                exact = sum(a == b for a, b in zip(g5, h5)) / len(g5)
                p(f"   {name:16}{'LLM −2…+2':8} точно {exact:.2f}, ±1 балл "
                  f"{sum(abs(a - b) <= 1 for a, b in zip(g5, h5)) / len(g5):.2f}, Спирмен {spearman(g5, h5):.2f}")

    gold = [(raw, rub[texts[rid][s:e].strip()]) for rid in done for s, e, raw in segs["ручные"][rid]
            if TONE3.get(raw) in LABELS and texts[rid][s:e].strip()]
    if gold:
        acc, f1, conf = f1_report([(TONE3[raw], r[0]) for raw, r in gold])
        num = [(TONE_NUM[raw], r[1]) for raw, r in gold if raw in TONE_NUM]
        rho = spearman([a for a, _ in num], [b for _, b in num]) if len(num) > 2 else float("nan")
        p("\nРучная шкала: " + ", ".join(f"{k} {sum(raw == k for raw, _ in gold)}" for k in TONE_NUM))
        p(f"rubert на ручных сегментах: n={len(gold)}, точность {acc:.2f}, macro-F1 {f1:.2f}, "
          f"Спирмен со шкалой −2…+2 {rho:.2f}")
        p("   человек \\ модель " + "".join(f"{c[:4]:>7}" for c in LABELS))
        for g in LABELS:
            p(f"   {g:18}" + "".join(f"{conf[(g, c)]:>7}" for c in LABELS))

    text = "\n".join(lines)
    (HERE / "data" / "segmentation_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

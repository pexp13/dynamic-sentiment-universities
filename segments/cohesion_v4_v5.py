# -*- coding: utf-8 -*-
"""Когезионные классики, адаптированные под русский:

В4 — TextTiling (Hearst, 1997): скользящее окно по предложениям, косинус
     лексических векторов соседних блоков, границы по глубине провалов.
В5 — C99 (Choi, 2000): матрица схожести предложений -> ранговая матрица ->
     дивизивная кластеризация, максимизирующая внутреннюю плотность.

Адаптация: базовая единица — предложение (razdel), а не 20-словный
псевдосегмент (отзывы короткие); токены стеммируются Snowball'ом, чтобы
русская морфология не разрывала лексическую когезию; стоп-слова убраны.
"""
import csv
import math
import re
from collections import Counter

from nltk.stem.snowball import SnowballStemmer
from razdel import sentenize

STEM = SnowballStemmer("russian")
TOKEN_RE = re.compile(r"[а-яёa-z]+", re.IGNORECASE)
STOP = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли
если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя
ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без
будто чего раз тоже себе под будет ж тогда кто этот того потому этого какой
совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех
никогда можно при наконец два об другой хоть после над больше тот через эти нас
про всего них какая много разве три эту моя впрочем хорошо свою этой перед
иногда лучше чуть том нельзя такой им более всегда конечно всю между это вас
она они оно мы вы наш ваш свой весь который которая которое которые очень
просто быть также туда сюда затем итак например
""".split())


def sent_vectors(text):
    """Предложения с оффсетами + лексические векторы (стеммы без стоп-слов)."""
    sents = [s for s in sentenize(text) if s.text.strip()]
    vecs = []
    for s in sents:
        toks = [STEM.stem(t.lower()) for t in TOKEN_RE.findall(s.text)]
        vecs.append(Counter(t for t in toks if t not in STOP and len(t) > 2))
    return sents, vecs


def cosine(a, b):
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


# ---------------------------------------------------------------- TextTiling
def texttiling_boundaries(vecs, k=2):
    """Индексы границ (после предложения i) по глубине провалов когезии."""
    n = len(vecs)
    if n < 4:
        return []
    gaps = []
    for i in range(n - 1):
        left = Counter()
        for v in vecs[max(0, i - k + 1):i + 1]:
            left.update(v)
        right = Counter()
        for v in vecs[i + 1:min(n, i + 1 + k)]:
            right.update(v)
        gaps.append(cosine(left, right))
    # сглаживание окном 3
    sm = [gaps[i] if i in (0, len(gaps) - 1)
          else (gaps[i - 1] + gaps[i] + gaps[i + 1]) / 3
          for i in range(len(gaps))]
    # глубина провала: подъём до пика слева и справа
    depths = []
    for i in range(len(sm)):
        l = i
        while l > 0 and sm[l - 1] >= sm[l]:
            l -= 1
        r = i
        while r < len(sm) - 1 and sm[r + 1] >= sm[r]:
            r += 1
        depths.append((sm[l] - sm[i]) + (sm[r] - sm[i]))
    mean = sum(depths) / len(depths)
    sd = math.sqrt(sum((d - mean) ** 2 for d in depths) / len(depths))
    cutoff = mean - sd / 2  # порог Хёрст
    cand = sorted((i for i, d in enumerate(depths) if d > cutoff and d > 0),
                  key=lambda i: -depths[i])
    # подавление соседних границ (минимум 2 предложения в сегменте)
    chosen = []
    for i in cand:
        if all(abs(i - j) > 1 for j in chosen):
            chosen.append(i)
    return sorted(chosen)


# ----------------------------------------------------------------------- C99
def c99_boundaries(vecs, mask=11, max_segs=None, target=None):
    """Дивизивная кластеризация Choi по ранговой матрице.

    target: точное число сегментов (адаптация: авто-остановка Choi по
    градиенту μ+1.2σ на коротких отзывах вырождается — у 37/84 отзывов ни
    одной границы, — поэтому гранулярность фиксируем по числу абзацев,
    а C99 решает только, где проходят границы)."""
    n = len(vecs)
    if n < 3:
        return []
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            sim[i][j] = sim[j][i] = cosine(vecs[i], vecs[j])
    # ранговая матрица: доля соседей в маске с меньшей схожестью
    half = min(mask, n) // 2
    rank = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            lo_i, hi_i = max(0, i - half), min(n, i + half + 1)
            lo_j, hi_j = max(0, j - half), min(n, j + half + 1)
            lower = total = 0
            for a in range(lo_i, hi_i):
                for b in range(lo_j, hi_j):
                    if a == i and b == j:
                        continue
                    total += 1
                    if sim[a][b] < sim[i][j]:
                        lower += 1
            rank[i][j] = lower / total if total else 0.0
    # префиксные суммы для быстрых сумм по квадратам
    pref = [[0.0] * (n + 1) for _ in range(n + 1)]
    for i in range(n):
        for j in range(n):
            pref[i + 1][j + 1] = (rank[i][j] + pref[i][j + 1]
                                  + pref[i + 1][j] - pref[i][j])

    def sq_sum(a, b):  # сумма rank по сегменту предложений [a..b]
        return (pref[b + 1][b + 1] - pref[a][b + 1]
                - pref[b + 1][a] + pref[a][a])

    def density(bounds):
        pts = [0] + [b + 1 for b in bounds] + [n]
        s = area = 0.0
        for a, b in zip(pts, pts[1:]):
            s += sq_sum(a, b - 1)
            area += (b - a) ** 2
        return s / area

    if target is not None:
        max_segs = min(target, n)
    else:
        max_segs = max_segs or n - 1
    bounds, gains, snapshots = [], [], []
    d_prev = density(bounds)
    for _ in range(max_segs - 1):
        best, best_d = None, None
        for cand in range(n - 1):
            if cand in bounds:
                continue
            d = density(sorted(bounds + [cand]))
            if best_d is None or d > best_d:
                best, best_d = cand, d
        if best is None:
            break
        bounds = sorted(bounds + [best])
        gains.append(best_d - d_prev)
        snapshots.append(list(bounds))
        d_prev = best_d
    if not gains:
        return []
    if target is not None:
        return snapshots[-1]
    mean = sum(gains) / len(gains)
    sd = math.sqrt(sum((g - mean) ** 2 for g in gains) / len(gains))
    thr = mean + 1.2 * sd  # порог Choi
    m = 0
    while m < len(gains) and gains[m] > thr:
        m += 1
    return snapshots[m - 1] if m else []


# --------------------------------------------------------------------- вывод
def segments_from_boundaries(text, sents, bounds):
    pts = [0] + [b + 1 for b in bounds] + [len(sents)]
    return [text[sents[a].start:sents[b - 1].stop].strip()
            for a, b in zip(pts, pts[1:])]


if __name__ == "__main__":
    with open("../tabiturient_parser/urfu_reviews.csv", encoding="utf-8-sig") as f:
        reviews = list(csv.DictReader(f))
    def n_paragraphs(text):
        return len([p for p in re.split(r"\n\s*\n", text) if p.strip()])

    out = {
        "segments_v4_texttiling.csv":
            lambda text, vecs: texttiling_boundaries(vecs),
        "segments_v5_c99.csv":
            lambda text, vecs: c99_boundaries(vecs, target=n_paragraphs(text)),
    }
    for path, fn in out.items():
        total = 0
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["review_id", "sentiment_doc", "seg_num", "seg_len", "seg_text"])
            for r in reviews:
                sents, vecs = sent_vectors(r["text"])
                segs = segments_from_boundaries(r["text"], sents, fn(r["text"], vecs))
                for i, s in enumerate(segs, 1):
                    w.writerow([r["id"], r["sentiment"], i, len(s), s])
                total += len(segs)
        print(f"{path}: {total} segments, avg {total/len(reviews):.1f} per review")

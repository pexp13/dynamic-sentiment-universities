"""Самоназванный статус автора и жанр поста в вузовских пабликах ВК.

Статус ищется по формулировкам от первого лица: «я студентка 2 курса»,
«учусь на третьем курсе», «я закончил», «меня отчислили», «собираюсь поступать»,
«я преподаю». Пост с совпадениями из разных статусов — «неоднозначно».

Жанр (правила):
- объявление — ищу соседа / квартиру, продам, найден пропуск, опрос, вакансия;
- вопрос — больше половины предложений вопросительные или есть формулы
  «подскажите», «кто знает», «посоветуйте» без развёрнутой истории;
- рассказ / мнение — остальное (в т.ч. история с вопросом в конце).

Вход:  data/vk_clean.jsonl (после clean.py)
Выход: data/vk_labeled.jsonl — посты от --min-sent предложений с полями status, genre;
       vuz_status_sample.md — выборка для ручной проверки статуса и жанра.
Запуск: python vuz_status.py [--min-sent 3]
"""
import argparse
import json
import random
import re
from collections import Counter

from vkapi import HERE

COURSE = r"(?:перв|втор|трет|четв[её]рт|пят|шест)\w*|\d"
PATTERNS = {
    "абитуриент": [
        r"\bя\s+(?:сейчас\s+)?абитуриент\w*",
        r"\b(?:собираюсь|хочу|планирую|думаю|буду|мечтаю)\s+(?:в\s+\S+\s+)?поступ\w*",
        r"\bпоступаю\b",
        r"\bв\s+этом\s+году\s+поступа\w*",
    ],
    "студент": [
        r"\bя\s+(?:сейчас\s+)?(?:студент\w*|первокурсни\w*|второкурсни\w*|магистрант\w*|аспирант\w*)",
        rf"\b(?:я\s+)?учусь\s+на\s+(?:{COURSE})\s*-?\w*\s+курс\w*",
        rf"\bя\s+(?:сейчас\s+)?на\s+(?:{COURSE})\s*-?\w*\s+курс\w*",
        r"\bя\s+(?:сейчас\s+|тоже\s+|тут\s+|здесь\s+)?учусь\b",
        r"\bмы\s+с\s+одногруппни\w*",
    ],
    "выпускник": [
        r"\bя\s+(?:уже\s+)?выпускни\w*",
        r"\bя\s+(?:уже\s+)?(?:закончил|окончил|выпустил)\w*",
        r"\b(?:закончил|окончил)[аи]?\s+(?:его|этот|наш|в\s+\d{4})",
        r"\bкогда\s+я\s+(?:там\s+|тут\s+|здесь\s+)?учил(?:ся|ась)",
        r"\bв\s+мои\s+(?:студенческие\s+)?(?:годы|времена)",
    ],
    # только свершившееся и про себя: не «меня отчислят?», не «после отчисления выдают…»
    "отчисленный": [
        r"\bменя\s+(?:в\s+итоге\s+|всё\s+же\s+|всё-таки\s+|уже\s+)?отчислили\b",
        r"\bя\s+(?:в\s+итоге\s+|сам[аи]?\s+|уже\s+)?отчислил(?:ся|ась)\b",
        r"\bя\s+забрал[аи]?\s+документы",
        r"\bпосле\s+(?:моего|своего)\s+отчислени\w*",
        r"\bкогда\s+меня\s+отчислили\b",
    ],
    "преподаватель": [
        r"\bя\s+(?:сам\w*\s+)?(?:преподаватель|преподавательница|препод|доцент|профессор)\b",
        r"\bя\s+преподаю\b",
        r"\b(?:мои\s+студенты|на\s+моих\s+парах|у\s+меня\s+на\s+парах)\b",
    ],
}
COMPILED = {k: [re.compile(p, re.I) for p in v] for k, v in PATTERNS.items()}

AD = re.compile(
    r"\bищу\s+(?:сосед\w*|квартир\w*|комнат\w*|репетитор\w*|подработк\w*|работу)|\bсда(?:м|ю|ётся|ется)\b|"
    r"\bпрода(?:м|ю|ётся|ется)\b|\bкуплю\b|\bотдам\b|\bнайден[аоы]?\b|\bпотерял[аи]?\b|"
    r"\bвакансия\b|\bопрос\b|\bанкет\w*|\bисследовани\w+\s+(?:о|об|про|на\s+тему)|"
    r"\bприглашаем\b|\bнабор\s+в\b|\bрозыгрыш\w*|\bподселени\w*|\bаренд\w*",
    re.I)
ASK = re.compile(
    r"\bподскаж\w*|\bкто\s+(?:знает|в\s+курсе|сталкивал\w*|поступал\w*|учится|учился|может|проходил\w*)\b|"
    r"\bпосовет\w*|\bпомоги\w*|\bрасскаж\w*|\bподел\w+сь\b|\bстоит\s+ли\b|\bкак\s+(?:там|вообще)\b|"
    r"\bищу\b|\bнуж(?:на|ен|но|ны)\s+(?:помощь|совет|информаци\w*)|\bесть\s+(?:ли\s+)?кто\b|\bкто-(?:нибудь|то)\b|"
    r"\bс\s+кем\s+можно\b|\bнапишите\b|\bлайкн\w*|\bпоставьте\s+лайк|\bпо\s+лайкам\b|"
    r"\bбуду\s+(?:очень\s+)?(?:рад|благодар|признател)\w*|\bзаранее\s+(?:спасибо|благодар)\w*|"
    r"\bинтересует\b|\bхотел[аи]?\s+бы\s+(?:узнать|задать|спросить)|\bхочу\s+(?:узнать|спросить)\b|"
    r"\bотзовите\w*|\bоткликни\w*|\bнайдись\b|\bтребуются\b|\bреспондент\w*|\bучасти[ея]\s+в\b|"
    r"\bпройти\s+(?:тест|опрос)|\bпознаком\w+|\bзнакомств\w*",
    re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")


def sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(text) if len(s.strip()) > 3]


def detect_status(text):
    hits = {}
    for status, pats in COMPILED.items():
        for p in pats:
            m = p.search(text)
            if m:
                hits[status] = m.group(0)
                break
    if not hits:
        return None, {}
    return (next(iter(hits)) if len(hits) == 1 else "неоднозначно"), hits


def detect_genre(text, sents):
    if AD.search(text):
        return "объявление"
    questions = sum(s.rstrip().endswith("?") for s in sents)
    if questions / len(sents) > 0.5:
        return "вопрос"
    # просьба (подсказать, поделиться, найти, помочь) или вопрос в коротком тексте —
    # запрос; длинная история (от 8 предложений) с вопросом в конце остаётся рассказом
    if (ASK.search(text) or questions) and len(sents) < 8:
        return "вопрос"
    return "рассказ / мнение"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-sent", type=int, default=3, help="минимум предложений в посте")
    args = ap.parse_args()

    labeled, total = [], 0
    for line in open(HERE / "data" / "vk_clean.jsonl", encoding="utf-8"):
        p = json.loads(line)
        total += 1
        sents = sentences(p["text"])
        if len(sents) < args.min_sent:
            continue
        p["status"], p["status_match"] = detect_status(p["text"])
        p["genre"] = detect_genre(p["text"], sents)
        p["n_sent"] = len(sents)
        labeled.append(p)

    out = HERE / "data" / "vk_labeled.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for p in labeled:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    with_status = [p for p in labeled if p["status"]]
    print(f"Постов: {total}, от {args.min_sent} предложений: {len(labeled)}, со статусом: {len(with_status)}")
    print("Жанр (все длинные):", Counter(p["genre"] for p in labeled).most_common())
    print("\nСтатус × жанр:")
    statuses = list(PATTERNS) + ["неоднозначно"]
    genres = ["рассказ / мнение", "вопрос", "объявление"]
    cnt = Counter((p["status"], p["genre"]) for p in with_status)
    print(f"  {'':16}" + "".join(f"{g[:16]:>18}" for g in genres))
    for s in statuses:
        print(f"  {s:16}" + "".join(f"{cnt[(s, g)]:>18}" for g in genres))
    attributed = sum(1 for p in with_status if p["genre"] == "рассказ / мнение" and p["vuz"])
    print(f"\nРассказ / мнение со статусом и вузом (не сетевые): {attributed}")

    # выборка для ручной проверки: статус — до 12 на класс; жанр — 30 случайных длинных постов
    random.seed(7)
    lines = ["# Проверка статуса и жанра", "",
             "Для каждого поста: верно ли определены статус автора и жанр?", ""]
    for status in statuses:
        group = [p for p in with_status if p["status"] == status]
        if not group:
            continue
        lines += [f"## Статус: {status} ({len(group)})", ""]
        for i, p in enumerate(random.sample(group, min(12, len(group))), 1):
            lines += sample_entry(i, p)
    lines += ["## Жанр: 30 случайных длинных постов", ""]
    for i, p in enumerate(random.sample(labeled, 30), 1):
        lines += sample_entry(i, p)
    (HERE / "vuz_status_sample.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Сохранено: {out}; выборка для проверки: vuz_status_sample.md")


def sample_entry(i, p):
    text = p["text"].strip()
    text = text[:700] + (" […]" if len(text) > 700 else "")
    return [f"**{i}. {p['vuz'] or 'сеть'} · {p['date'][:10]}** · статус: {p['status']} "
            f"{p['status_match'] or ''} · жанр: **{p['genre']}**", "",
            "> " + text.replace("\n", "\n> "), ""]


if __name__ == "__main__":
    main()

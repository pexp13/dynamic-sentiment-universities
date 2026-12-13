"""Сегментация текстов о вузах несколькими методами из ../segments.

Методы (масштабируются на весь корпус):
  v1 — абзацы; v2 — предложения (razdel); v4 — TextTiling; v5 — C99.
v3 (LLM-якоря) и v6 (cross-segment ruBERT) на полный корпус сейчас не запускаются:
v3 размечался вручную, весов модели v6 локально нет.

Каждому сегменту приписывается тема (объект оценки) по словарю тем
из ../segments/build_sentiment_dashboard.py (скопирован: тот модуль при импорте
сам собирает дашборды).

Вход:  data/tabiturient_clean.jsonl, data/vk_labeled.jsonl
Выход: data/segments.jsonl — строка = документ × метод: {doc_id, method, segments: [{i, text, theme}]}
Запуск: python segment.py
"""
import json
import re
import sys
from collections import Counter

from vkapi import HERE

sys.path.insert(0, str(HERE.parent / "segments"))
from cohesion_v4_v5 import (c99_boundaries, segments_from_boundaries,  # noqa: E402
                            sent_vectors, texttiling_boundaries)
from segment_v1_v2 import paragraphs  # noqa: E402

THEMES = [
    ("Преподаватели", ["преподав", "лектор", "педагог", "профессор", "учител", "препод"]),
    ("Учебная программа", ["программ", "предмет", "дисциплин", "учебн", "лекци",
                           "семинар", "практик", "знани", "курс", "пары"]),
    ("Нагрузка и оценки", ["нагрузк", "брс", "балл", "сесси", "экзамен", "зачёт",
                           "зачет", "оценк", "расписан", "дедлайн", "выгоран",
                           "отчисл", "пересдач"]),
    ("Деканат и бюрократия", ["деканат", "декан", "бюрократ", "справк", "документ",
                              "администрац", "заявлен", "отдел кадров"]),
    ("Общежитие", ["общежит", "общаг", "коменд", "комнат", "блок", "заселен"]),
    ("Инфраструктура", ["аудитор", "оборудован", "библиотек", "столов", "корпус",
                        "кампус", "ремонт", "wi-fi", "техническ", "оснащен",
                        "здани", "буфет"]),
    ("Деньги", ["стипенди", "стоимост", "платн", "бюджет", "оплат", "цена",
                "контракт", "взятк", "деньг"]),
    ("Внеучебная жизнь", ["внеучеб", "спорт", "физкультур", "секц", "мероприят",
                          "профсоюз", "конференц", "конкурс", "обмен", "студсовет",
                          "олимпиад", "волонт"]),
    ("Карьера", ["трудоустрой", "карьер", "диплом", "выпускник", "стажиров",
                 "работодател", "компан", "партнёр", "партнер", "ваканси"]),
    ("Студенты и атмосфера", ["студент", "контингент", "одногруппник", "атмосфер",
                              "коллектив", "друз", "общени", "тусов"]),
    ("Поступление и ожидания", ["поступл", "абитуриент", "ожидан", "егэ", "приём",
                                "прием", "выбор вуза", "реклам", "бакалавр",
                                "магистрат", "направлени"]),
    ("Итог и рекомендация", ["итог", "рекоменд", "вывод", "заключ", "совет",
                             "предостереж", "призыв", "резюме"]),
]


def theme_of(text):
    t = text.lower()
    best, best_score = "Прочее", 0
    for name, keys in THEMES:
        score = sum(t.count(k) for k in keys)
        if score > best_score:
            best, best_score = name, score
    return best


def n_paragraphs(text):
    return len([p for p in re.split(r"\n\s*\n", text) if p.strip()])


def segment_all(text):
    sents, vecs = sent_vectors(text)
    return {
        "v1": paragraphs(text),
        "v2": [s.text for s in sents],  # sent_vectors отдаёт объекты razdel
        "v4": segments_from_boundaries(text, sents, texttiling_boundaries(vecs)),
        "v5": segments_from_boundaries(text, sents, c99_boundaries(vecs, target=n_paragraphs(text))),
    }


def load_docs():
    for line in open(HERE / "data" / "tabiturient_clean.jsonl", encoding="utf-8"):
        yield json.loads(line)
    for line in open(HERE / "data" / "vk_labeled.jsonl", encoding="utf-8"):
        yield json.loads(line)


def main():
    out = open(HERE / "data" / "segments.jsonl", "w", encoding="utf-8")
    n_docs, n_segs = Counter(), Counter()
    for doc in load_docs():
        for method, segs in segment_all(doc["text"]).items():
            segs = [s for s in segs if s.strip()]
            out.write(json.dumps({
                "doc_id": doc["id"], "source": doc["source"], "method": method,
                "segments": [{"i": i, "text": s, "theme": theme_of(s)} for i, s in enumerate(segs)],
            }, ensure_ascii=False) + "\n")
            n_segs[(doc["source"], method)] += len(segs)
        n_docs[doc["source"]] += 1
    out.close()
    for src in n_docs:
        row = ", ".join(f"{m}: {n_segs[(src, m)]} ({n_segs[(src, m)] / n_docs[src]:.1f} на текст)"
                        for m in ("v1", "v2", "v4", "v5"))
        print(f"{src}: {n_docs[src]} текстов — {row}")


if __name__ == "__main__":
    main()

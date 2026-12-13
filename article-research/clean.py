"""Чистка корпусов: «Табитуриент» и вузовские паблики ВК.

Что делает:
- убирает рекламу, репосты, закрепы, пустые и короткие тексты;
- срезает служебные хвосты ВК («Анонимно», «Анон», хэштеги, «прислал подписчик»),
  а пометку анонимности сохраняет отдельным полем;
- маскирует персональные данные: ФИО → [ИМЯ], упоминания ВК → [ИМЯ],
  телефоны → [ТЕЛЕФОН], почта → [EMAIL], ссылки → [ССЫЛКА];
- убирает дубли внутри и между пабликами (по нормализованному началу текста);
  посты, найденные в пабликах разных вузов, помечает как сетевые (vuz = None).

Вход:  ../tabiturient_parser/all_reviews.csv, vuz_pabliks.csv + data/raw/<паблик>.jsonl
Выход: data/tabiturient_clean.jsonl, data/vk_clean.jsonl, data/clean_report.txt
Запуск: python clean.py
"""
import csv
import json
import re
from collections import Counter

import pymorphy3

from vkapi import HERE

TABITURIENT_CSV = HERE.parent / "tabiturient_parser" / "all_reviews.csv"
MIN_LEN = {"tabiturient": 200, "vk": 40}

morph = pymorphy3.MorphAnalyzer()

# --- маски персональных данных ------------------------------------------------

VK_MENTION = re.compile(r"\[(?:id|club|public)\d+\|[^\]]*\]|@[A-Za-z0-9_.]{3,}")
URL = re.compile(r"(?:https?://|www\.)\S+|\b(?:vk\.(?:com|ru|cc)|t\.me)/\S+", re.I)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE = re.compile(r"(?<!\d)(?:\+7|8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)")
INITIALS = re.compile(
    r"\b[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?\s+[А-ЯЁ]\.\s?[А-ЯЁ]\.?"        # Иванов И.И.
    r"|\b[А-ЯЁ]\.\s?[А-ЯЁ]\.\s?[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?")      # И.И. Иванов
WORD = re.compile(r"[А-ЯЁа-яё]+(?:-[А-ЯЁа-яё]+)?")
NAME_TAGS = ("Name", "Surn", "Patr")
# после этих слов фамилия — часть названия вуза, улицы, станции: не маскируем
EPONYM_BEFORE = {"им", "имени", "ул", "улица", "улицы", "улице", "пр", "проспект", "проспекта",
                 "проспекте", "бульвар", "бульвара", "площадь", "площади", "метро", "станция",
                 "переулок", "набережная", "шоссе", "памятник", "музей", "театр"}
# эпонимы вузов и публичные исторические фигуры (леммы)
FAMOUS = {
    "герцен", "пушкин", "плеханов", "ломоносов", "бауман", "пирогов", "кутафин", "вернадский",
    "губкин", "менделеев", "тимирязев", "сеченов", "кант", "лебедев", "косыгин", "павлов",
    "бунин", "лобачевский", "ельцин", "горький", "гоголь", "толстой", "достоевский", "чехов",
    "лермонтов", "маяковский", "шекспир", "ленин", "сталин", "маркс", "энгельс", "петр", "пётр",
    "рюрик", "путин", "гагарин", "королёв", "королев", "циолковский", "менделеев", "павлов",
    "чубайс", "лужков", "тарковский", "сахаров", "лихачёв", "лихачев", "иванников", "баста",
}
SURNAME_SUFFIX = re.compile(
    r"(?:ов|ова|ев|ева|ёв|ёва|ин|ина|ын|ына|ский|ская|цкий|цкая|енко|ко|ук|юк|чук|"
    r"дзе|швили|ян|янц|ич|вич|ых|их|ман|берг)$", re.I)


def name_tag(word):
    """Тег имени/фамилии/отчества. Фамилия или отчество в первом разборе — берём
    при любой уверенности (у несклоняемых вроде «Моисеенко» она низкая, но все
    разборы — фамилия); имя — только при уверенном разборе."""
    parses = morph.parse(word)
    top = parses[0]
    for tag in ("Surn", "Patr"):
        if tag in top.tag:
            return tag
    for p in parses[:2]:
        if p.score >= 0.3:
            for tag in NAME_TAGS:
                if tag in p.tag:
                    return tag
    return None


def is_famous(word):
    # только основной разбор: иначе «Петров» (род. п. мн. ч. от «Пётр») сойдёт за эпоним
    return morph.parse(word)[0].normal_form in FAMOUS


def unknown_surname(word):
    """Слова нет в словаре, а окончание фамильное («Маховская», «Моисеенко»)."""
    return (not morph.word_is_known(word.lower()) and len(word) > 3
            and SURNAME_SUFFIX.search(word) is not None)


def at_sentence_start(text, start):
    before = text[:start].rstrip(" \t«\"(")
    return not before or before[-1] in ".!?\n…"


def mask_names(text):
    """ФИО → [ИМЯ]. Слово с заглавной маскируется, если это отчество или фамилия
    (по словарю или по фамильному окончанию у незнакомого слова), либо имя рядом
    с другим антропонимом («Иван Петрович», «Анна Смирнова»). Не маскируются
    одиночные имена («Катя сказала»), эпонимы вузов и улиц («им. Герцена»,
    «проспект Вернадского») и известные исторические фигуры."""
    def initials(m):
        # «РНИМУ им. Н.И. Пирогова» — эпоним, не маскируем
        before = WORD.findall(text[max(0, m.start() - 12):m.start()])
        return m.group() if before and before[-1].lower() in EPONYM_BEFORE else "[ИМЯ]"

    text = INITIALS.sub(initials, text)
    tokens = list(WORD.finditer(text))
    tags = []
    for i, m in enumerate(tokens):
        w = m.group()
        prev = tokens[i - 1].group().lower() if i else ""
        caps = len(w) > 1 and w.isupper()  # слова КАПСОМ — эмфаза, а не имена
        if not w[0].isupper() or caps or prev in EPONYM_BEFORE or is_famous(w):
            tags.append(None)
            continue
        tag = name_tag(w)
        if tag is None and unknown_surname(w) and not at_sentence_start(text, m.start()):
            tag = "Surn"
        tags.append(tag)
    mask = [False] * len(tokens)
    for i, tag in enumerate(tags):
        if tag in ("Surn", "Patr"):
            mask[i] = True
        elif tag == "Name":
            near = [tags[j] for j in (i - 1, i + 1) if 0 <= j < len(tags)]
            mask[i] = any(near)
    out, pos = [], 0
    for m, hide in zip(tokens, mask):
        if hide:
            out.append(text[pos:m.start()])
            out.append("[ИМЯ]")
            pos = m.end()
    out.append(text[pos:])
    text = "".join(out)
    return re.sub(r"\[ИМЯ\](?:\s*\[ИМЯ\])+", "[ИМЯ]", text)


def mask_pii(text, counter):
    for pattern, label in ((VK_MENTION, "[ИМЯ]"), (EMAIL, "[EMAIL]"), (URL, "[ССЫЛКА]"),
                           (PHONE, "[ТЕЛЕФОН]")):
        text, n = pattern.subn(label, text)
        counter[label] += n
    masked = mask_names(text)
    counter["ФИО"] += masked.count("[ИМЯ]") - text.count("[ИМЯ]")
    return masked


# --- служебное ВК -------------------------------------------------------------

ANON_LINE = re.compile(r"^\s*(?:#?\s*)?(?:не\s+)?анон(?:имно)?\.?\s*$", re.I)
ANON_TAIL = re.compile(r"[\s,.;!(-]*\(?\b(не\s+)?анон(?:имно)?\b\)?\s*[.!]*\s*$", re.I)
SERVICE_LINE = re.compile(
    r"^\s*(?:#\S+\s*)+$"                                   # строка из одних хэштегов
    r"|^\s*(?:прислал[аи]?\s+подписчи\w*|подписчик\w*\s+прислал\w*|от\s+подписчи\w*)\b.*$"
    r"|^\s*(?:найдись|найду)\s+по\s+лайкам\s*$",
    re.I)
AD_HINTS = re.compile(
    r"\berid\b|реклам\w*|промокод|скидк\w+|розыгрыш|подписывай\w*|переходи\w*\s+по\s+ссылк|"
    r"\bвакансия\b|\bзаработ\w+\s+от\b|\bкупить\b|\bцена\b",
    re.I)


def strip_vk_service(text):
    """Срезает служебные строки и хвост «Анонимно»; возвращает (текст, anon)."""
    anon = None
    lines = []
    for line in text.splitlines():
        if ANON_LINE.match(line):
            anon = not line.strip().lower().startswith("не")
            continue
        if SERVICE_LINE.match(line):
            continue
        lines.append(line)
    text = "\n".join(lines).strip()
    m = ANON_TAIL.search(text)
    if m:
        anon = not m.group(1)
        text = text[:m.start()].rstrip()
    return text, anon


def norm_key(text):
    return re.sub(r"\W+", " ", text.lower()).strip()[:300]


def tidy(text):
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# --- корпуса ------------------------------------------------------------------

def clean_tabiturient(report):
    drop, pii = Counter(), Counter()
    out, seen = [], set()
    with open(TABITURIENT_CSV, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        text = tidy(r["text"])
        if len(text) < MIN_LEN["tabiturient"]:
            drop["короткий"] += 1
            continue
        key = norm_key(text)
        if r["id"] in seen or key in seen:
            drop["дубль"] += 1
            continue
        seen.update((r["id"], key))
        out.append({
            "id": f"tab_{r['id']}",
            "source": "tabiturient",
            "vuz": r["vuz"],
            "date": r["date"],
            "status": r["author_status"],
            "status_source": "форма",
            "author_sentiment": r["sentiment"],
            "institute": r["institute"],
            "likes": int(r["likes"] or 0),
            "views": int(re.sub(r"\D", "", r["views"]) or 0),
            "text": mask_pii(text, pii),
        })
    report.append(("Табитуриент", len(rows), len(out), drop, pii))
    return out


def clean_vk(report):
    """Пост, найденный в пабликах РАЗНЫХ вузов, — сетевой: одна копия, vuz = None
    (сети пабликов с общими админами публикуют одно и то же под разными вузами)."""
    drop, pii = Counter(), Counter()
    out, seen = [], {}
    with open(HERE / "vuz_pabliks.csv", encoding="utf-8") as f:
        pabliks = list(csv.DictReader(f))
    vuz_of = {pb["screen_name"]: pb["city"] for pb in pabliks}

    # первый проход: в пабликах каких вузов встречается каждый текст
    vuzes_by_key = {}
    for pb in pabliks:
        path = HERE / "data" / "raw" / f"{pb['screen_name']}.jsonl"
        if not path.exists():
            continue
        for line in open(path, encoding="utf-8"):
            text, _ = strip_vk_service(tidy(json.loads(line)["text"]))
            vuzes_by_key.setdefault(norm_key(text), set()).add(pb["city"])

    total = 0
    for pb in pabliks:
        path = HERE / "data" / "raw" / f"{pb['screen_name']}.jsonl"
        if not path.exists():
            continue
        for line in open(path, encoding="utf-8"):
            p = json.loads(line)
            total += 1
            if p["is_ad"]:
                drop["реклама (метка ВК)"] += 1
                continue
            if p["is_repost"]:
                drop["репост"] += 1
                continue
            if p["is_pinned"]:
                drop["закреп"] += 1
                continue
            text, anon = strip_vk_service(tidy(p["text"]))
            if len(text) < MIN_LEN["vk"]:
                drop["короткий / пустой"] += 1
                continue
            if len(AD_HINTS.findall(text)) >= 2 or len(URL.findall(text)) >= 3:
                drop["реклама (эвристика)"] += 1
                continue
            key = norm_key(text)
            if key in seen:
                if seen[key] == pb["screen_name"]:
                    drop["дубль (тот же паблик)"] += 1
                elif vuz_of[seen[key]] == pb["city"]:
                    drop["дубль (другой паблик того же вуза)"] += 1
                else:
                    drop["дубль (сетевой, паблик другого вуза)"] += 1
                continue
            seen[key] = pb["screen_name"]
            vuzes = vuzes_by_key.get(key, {pb["city"]})
            network = len(vuzes) > 1
            out.append({
                "id": f"vk_{p['post_id']}",
                "source": "vk",
                "vuz": None if network else pb["city"],
                "network": network,
                "network_vuzes": sorted(vuzes) if network else [],
                "screen_name": pb["screen_name"],
                "date": p["date"],
                "anon": anon,
                "author": p["author"],
                "comments": p["comments"],
                "likes": p["likes"],
                "views": p["views"],
                "text": mask_pii(text, pii),
            })
    report.append(("ВКонтакте", total, len(out), drop, pii))
    return out


def save(rows, name):
    with open(HERE / "data" / name, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    report = []
    tab = clean_tabiturient(report)
    vk = clean_vk(report)
    save(tab, "tabiturient_clean.jsonl")
    save(vk, "vk_clean.jsonl")

    lines = []
    for name, total, kept, drop, pii in report:
        lines.append(f"{name}: было {total}, осталось {kept}")
        lines += [f"  выброшено — {k}: {v}" for k, v in drop.most_common()]
        lines += [f"  замаскировано — {k}: {v}" for k, v in pii.most_common()]
    net = sum(r["network"] for r in vk)
    lines.append(f"ВК, сетевые посты (есть в пабликах разных вузов, vuz = None): {net} из {len(vk)}")
    lines.append("ВК, привязано к вузу: " + ", ".join(
        f"{k} {v}" for k, v in Counter(r["vuz"] for r in vk if r["vuz"]).most_common()))
    anon = Counter(r["anon"] for r in vk)
    lines.append(f"ВК, пометка анонимности: анонимно {anon[True]}, не анон {anon[False]}, нет пометки {anon[None]}")
    lines.append("Табитуриент, статусы: " + ", ".join(f"{k} {v}" for k, v in Counter(r['status'] for r in tab).most_common()))
    text = "\n".join(lines)
    (HERE / "data" / "clean_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

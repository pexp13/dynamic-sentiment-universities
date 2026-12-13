# -*- coding: utf-8 -*-
"""
Парсер отзывов о вузе с tabiturient.ru.

Как это работает:
  На странице https://tabiturient.ru/vuzu/<vuzid>/ отзывы подгружаются
  AJAX-запросом POST https://tabiturient.ru/ajax/ajsliv.php
  с параметрами: vuzid, limit (25, 50, 75...), sortby, sortby2.
  Кнопка «Показать ещё» просто увеличивает limit на 25 и запрашивает
  весь список заново, поэтому достаточно слать запросы с растущим limit,
  пока число отзывов не перестанет увеличиваться.

  Полный текст отзыва уже приходит в HTML: кнопка «Показать полностью...»
  лишь раскрывает скрытый <span class="slivmore-post-N">.

Использование:
  python tabiturient_parser.py               # УрФУ по умолчанию
  python tabiturient_parser.py --vuz mgu --out mgu_reviews.csv
"""

import argparse
import csv
import re
import sys
import time

import requests
from bs4 import BeautifulSoup

BASE = "https://tabiturient.ru"

MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4,
    "мая": 5, "июня": 6, "июля": 7, "августа": 8,
    "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}

# Тон отзыва задаёт автор при отправке. Он виден в двух местах сразу:
# класс блока request1/request2/request3 и смайлик аватарки smile1/2/3
# (соответствие 1:1 проверено на всех отзывах УрФУ).
SMILE_SENTIMENT = {"smile1": "positive", "smile2": "negative", "smile3": "neutral"}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "X-Requested-With": "XMLHttpRequest",
}


def parse_date(text):
    """'07 апреля 2026' -> '2026-04-07' (если не разобралось — исходная строка)."""
    m = re.search(r"(\d{1,2})\s+([а-яё]+)\s+(\d{4})", text.lower())
    if m and m.group(2) in MONTHS:
        return f"{m.group(3)}-{MONTHS[m.group(2)]:02d}-{int(m.group(1)):02d}"
    return text.strip()


def parse_reviews(html):
    """Разбирает HTML со списком отзывов (ответ ajsliv.php или блок #resultsliv)."""
    # lxml, если установлен: html.parser на разметке сайта иногда строит
    # кривое дерево (вкладывает текст отзыва внутрь <br>)
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:
        soup = BeautifulSoup(html, "html.parser")
    root = soup.find(id="resultsliv") or soup
    reviews = []
    # отзывы лежат в блоках request1/request2/request3
    # (позитивные/негативные/нейтральные — совпадает со смайликом smile1/2/3)
    for block in root.select("div.p20.request1, div.p20.request2, div.p20.request3"):
        text_div = block.select_one("div[style*=justify]")
        if text_div is None:
            continue

        # id отзыва — из id="likeval<id>" (есть у каждого отзыва);
        # запасной вариант — класс slivmore-pre-<id> кнопки «Показать полностью»
        review_id = None
        like_id_el = block.select_one("[id^=likeval]")
        if like_id_el:
            m = re.search(r"likeval(\d+)", like_id_el["id"])
            if m:
                review_id = m.group(1)
        for b in text_div.select("b[class*=slivmore-pre-]"):
            m = re.search(r"slivmore-pre-(\d+)", " ".join(b.get("class", [])))
            if m and review_id is None:
                review_id = m.group(1)
            b.decompose()  # убираем текст кнопки «...Показать полностью...»

        for br in text_div.find_all("br"):
            # не replace_with: если парсер вложил текст внутрь <br>,
            # замена стёрла бы его вместе с тегом
            br.insert_before("\n")
            br.unwrap()
        text = re.sub(r"\n{3,}", "\n\n", text_div.get_text().strip())

        # смайлик аватарки (smile1/smile2/smile3)
        avatar = block.select_one("table.avatarask2 img")
        smile = ""
        if avatar and avatar.get("src"):
            m = re.search(r"(smile\d+)", avatar["src"])
            smile = m.group(1) if m else ""

        # статус автора («Студент этого вуза:», «Абитуриент...» и т.п.) — жирный текст
        # с двоеточием; в общей ленте /slivlist перед ним идёт жирное название вуза
        status, vuz = "", ""
        for b in block.select("span.font2 b"):
            label = b.get_text(strip=True)
            if label.endswith(":"):
                status = label.rstrip(":")
                break
            if not vuz:
                vuz = label

        # теги (обычно институт/факультет)
        tags = [t.get_text(strip=True) for t in block.select("table.tag b")]

        # просмотры и дата: ячейки рядом с иконками eye.png и calen.png
        views, date = "", ""
        for img in block.select("img.likeimg"):
            src = img.get("src", "")
            cell = img.find_parent("td")
            if not cell:
                continue
            val_td = cell.find_next_sibling("td")
            while val_td is not None and not val_td.get_text(strip=True):
                val_td = val_td.find_next_sibling("td")
            if val_td is None:
                continue
            value = val_td.get_text(" ", strip=True)
            if "eye.png" in src:
                views = value.replace("\xa0", "").replace(" ", "")
            elif "calen.png" in src:
                date = parse_date(value)

        # лайки
        likes = ""
        like_el = block.select_one("[id^=likeval]")
        if like_el:
            likes = like_el.get_text(strip=True)

        reviews.append({
            "id": review_id or "",
            "vuz": vuz,
            "date": date,
            "author_status": status,
            "institute": "; ".join(tags),
            "sentiment": SMILE_SENTIMENT.get(smile, smile),
            "views": views,
            "likes": likes,
            "text": text,
        })
    return reviews


def fetch_all(vuzid, sortby="3", step=100, max_limit=5000, delay=2.0, session=None):
    """Тянет отзывы с растущим limit, пока их число не перестанет расти."""
    s = session or requests.Session()
    s.headers.update(HEADERS)
    s.headers["Referer"] = f"{BASE}/vuzu/{vuzid}/"

    reviews, limit = [], step
    while limit <= max_limit:
        for attempt in range(5):
            try:
                r = s.post(
                    f"{BASE}/ajax/ajsliv.php",
                    data={"vuzid": vuzid, "limit": limit, "sortby": sortby, "sortby2": ""},
                    timeout=30,
                )
                r.raise_for_status()
                r.encoding = "utf-8"
                break
            except requests.RequestException as e:
                wait = 5 * (attempt + 1)
                print(f"  limit={limit}: ошибка ({e.__class__.__name__}), "
                      f"повтор через {wait} с...", file=sys.stderr)
                time.sleep(wait)
        else:
            raise RuntimeError(
                "Сайт не отвечает. Подождите немного и запустите скрипт снова."
            )

        batch = parse_reviews(r.text)
        print(f"  limit={limit}: получено {len(batch)} отзывов")
        if len(batch) <= len(reviews):  # больше ничего не подгрузилось
            reviews = batch if len(batch) > len(reviews) else reviews
            break
        reviews = batch
        limit += step
        time.sleep(delay)  # вежливая пауза, чтобы не словить бан
    return reviews


def main():
    ap = argparse.ArgumentParser(description="Парсер отзывов с tabiturient.ru")
    ap.add_argument("--vuz", default="urfu", help="id вуза из URL (по умолчанию urfu)")
    ap.add_argument("--out", default=None, help="куда сохранить CSV")
    ap.add_argument("--sortby", default="3",
                    help="3 — по дате, 1 — по популярности, 2 — по лайкам")
    ap.add_argument("--delay", type=float, default=2.0,
                    help="пауза между запросами, сек")
    args = ap.parse_args()

    out = args.out or f"{args.vuz}_reviews.csv"
    print(f"Собираю отзывы: {BASE}/vuzu/{args.vuz}/")
    reviews = fetch_all(args.vuz, sortby=args.sortby, delay=args.delay)

    # дедупликация по id (на случай пересортировки между запросами)
    seen, unique = set(), []
    for rv in reviews:
        key = rv["id"] or rv["text"][:100]
        if key not in seen:
            seen.add(key)
            unique.append(rv)

    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(unique[0].keys()) if unique else
                                ["id", "vuz", "date", "author_status", "institute",
                                 "sentiment", "views", "likes", "text"])
        writer.writeheader()
        writer.writerows(unique)

    print(f"Готово: {len(unique)} отзывов -> {out}")


if __name__ == "__main__":
    main()

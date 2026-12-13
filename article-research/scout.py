"""Разведка пабликов: насколько каждый подходит для корпуса.

Вход:  candidates.csv  (screen_name, city, segment, note)
Выход: scout.csv + сводка в консоли.

По каждому паблику: подписчики, всего постов, дата первого поста, постов в месяц
за последний год, сколько месяцев из последних 36 покрыто постами, доля
рекламы/репостов/пустых, средняя длина текста и число комментариев.

Запуск:  python scout.py [candidates.csv] [--years 3]
"""
import argparse
import csv
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

from vkapi import HERE, VKError, call, load_env

MIN_TEXT = 20          # короче — считаем пустым постом
MIN_PER_MONTH = 40     # меньше — паблик слишком тихий для помесячных рядов
FIELDS = ["screen_name", "city", "segment", "status", "name", "members", "vk_city",
          "activity", "total_posts", "first_post", "posts_per_month_12m",
          "months_covered", "months_total", "min_month_posts", "share_text",
          "share_ads", "share_reposts", "mean_len", "mean_comments", "note"]


def month_key(ts):
    d = datetime.fromtimestamp(ts)
    return f"{d.year}-{d.month:02d}"


def fetch_posts(token, owner_id, since_ts, max_posts):
    """Посты новее since_ts, не больше max_posts; закреплённые пропускаем."""
    posts, offset = [], 0
    while offset < max_posts:
        resp = call("wall.get", token, owner_id=owner_id, count=100, offset=offset)
        items = resp["items"]
        if not items:
            break
        for p in items:
            if p.get("is_pinned"):
                continue
            if p["date"] < since_ts:
                return posts
            posts.append(p)
        offset += 100
    return posts


def first_post_date(token, owner_id, total):
    if not total:
        return ""
    resp = call("wall.get", token, owner_id=owner_id, count=1, offset=total - 1)
    return datetime.fromtimestamp(resp["items"][0]["date"]).date().isoformat() if resp["items"] else ""


def scout_group(token, group, years, max_posts):
    owner_id = -group["id"]
    now = datetime.now()
    since = now - timedelta(days=365 * years)
    year_ago = (now - timedelta(days=365)).timestamp()

    head = call("wall.get", token, owner_id=owner_id, count=1)
    total = head["count"]
    posts = fetch_posts(token, owner_id, since.timestamp(), max_posts)

    # месяцы окна, кроме текущего неполного
    months, d = [], datetime(now.year, now.month, 1)
    for _ in range(12 * years):
        d = (d - timedelta(days=1)).replace(day=1)
        months.append(f"{d.year}-{d.month:02d}")
    per_month = Counter(month_key(p["date"]) for p in posts)
    counts = [per_month.get(m, 0) for m in months]
    truncated = len(posts) >= max_posts

    texts = [p.get("text", "") for p in posts]
    long_texts = [t for t in texts if len(t) >= MIN_TEXT]
    n = len(posts) or 1
    return {
        "total_posts": total,
        "first_post": first_post_date(token, owner_id, total),
        "posts_per_month_12m": round(sum(1 for p in posts if p["date"] >= year_ago) / 12, 1),
        # при обрезке по max_posts старые месяцы неполные — покрытие не считаем
        "months_covered": "" if truncated else sum(1 for c in counts if c >= MIN_PER_MONTH),
        "months_total": len(months),
        "min_month_posts": "" if truncated else min(counts),
        "share_text": round(len(long_texts) / n, 2),
        "share_ads": round(sum(1 for p in posts if p.get("marked_as_ads")) / n, 2),
        "share_reposts": round(sum(1 for p in posts if p.get("copy_history")) / n, 2),
        "mean_len": round(statistics.mean(len(t) for t in long_texts)) if long_texts else 0,
        "mean_comments": round(statistics.mean(p.get("comments", {}).get("count", 0) for p in posts), 1) if posts else 0,
        "status": "обрезано" if truncated else "",
    }


def verdict(row):
    # «обрезано» — просто очень активный паблик, оценку не портит
    suffix = " (обрезано)" if row["status"] == "обрезано" else ""
    if (row["posts_per_month_12m"] or 0) < MIN_PER_MONTH:
        return "тихий" + suffix
    if row["share_text"] < 0.5:
        return "мало текста" + suffix
    if row["share_ads"] + row["share_reposts"] > 0.3:
        return "много рекламы" + suffix
    return "ok" + suffix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates", nargs="?", default=str(HERE / "candidates.csv"))
    ap.add_argument("--years", type=int, default=3)
    ap.add_argument("--max-posts", type=int, default=5000, help="потолок постов на паблик")
    ap.add_argument("--workers", type=int, default=6, help="сколько пабликов обходить параллельно")
    args = ap.parse_args()

    token = load_env().get("VK_SERVICE_TOKEN")
    if not token:
        sys.exit("В .env не заполнен VK_SERVICE_TOKEN")

    with open(args.candidates, encoding="utf-8-sig", newline="") as f:
        candidates = [r for r in csv.DictReader(f) if r.get("screen_name", "").strip()]
    names = [c["screen_name"].strip() for c in candidates]

    groups = {}
    for i in range(0, len(names), 400):
        resp = call("groups.getById", token, group_ids=",".join(names[i:i + 400]),
                    fields="members_count,city,activity")
        for g in resp["groups"]:
            groups[g["screen_name"].lower()] = g
            groups[f"club{g['id']}"] = groups[f"public{g['id']}"] = g

    def process(c):
        name = c["screen_name"].strip()
        row = {k: "" for k in FIELDS}
        row.update(screen_name=name, city=c.get("city", ""), segment=c.get("segment", ""), note=c.get("note", ""))
        g = groups.get(name.lower())
        if not g:
            row["status"] = "не найден"
        elif g.get("deactivated"):
            row["status"] = "удалён/заблокирован"
        elif g.get("is_closed"):
            row["status"] = "закрытый"
        else:
            row.update(name=g["name"], members=g.get("members_count", ""),
                       vk_city=g.get("city", {}).get("title", ""), activity=g.get("activity", ""))
            try:
                row.update(scout_group(token, g, args.years, args.max_posts))
            except VKError as e:
                row["status"] = f"ошибка {e.code}"
        row["status"] = verdict(row) if row["posts_per_month_12m"] != "" else row["status"]
        return row

    # VK отвечает медленно (секунды на запрос), поэтому пабликов обходим несколько сразу;
    # общий лимит частоты держит vkapi
    rows = [None] * len(candidates)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, c): i for i, c in enumerate(candidates)}
        for done, fut in enumerate(as_completed(futures), 1):
            row = rows[futures[fut]] = fut.result()
            print(f"[{done}/{len(candidates)}] {row['screen_name']} ... {row['status']}", flush=True)

    out = HERE / "scout.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'паблик':28} {'сегмент':10} {'подп.':>8} {'пост/мес':>9} {'покрыто':>8} {'текст':>6} {'комм.':>6}  статус")
    for r in rows:
        cov = f"{r['months_covered']}/{r['months_total']}" if r["months_covered"] != "" else "—"
        print(f"{r['screen_name'][:28]:28} {r['segment'][:10]:10} {str(r['members']):>8} "
              f"{str(r['posts_per_month_12m']):>9} {cov:>8} {str(r['share_text']):>6} "
              f"{str(r['mean_comments']):>6}  {r['status']}")
    print(f"\nСохранено: {out}")


if __name__ == "__main__":
    main()

"""Сбор постов пабликов из шорт-листа за период.

Вход:  shortlist.csv  (screen_name, city, segment, note)
Выход: data/raw/<screen_name>.jsonl — по посту на строку, ID авторов захешированы;
       data/coverage.csv — постов по месяцам для каждого паблика.

Паблик, у которого уже есть готовый .jsonl, пропускается (докачка после обрыва).
Запуск:  python collect.py [shortlist.csv] [--since 2023-10-01] [--until 2026-10-01]
"""
import argparse
import csv
import hashlib
import json
import secrets
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from vkapi import HERE, VKError, call, load_env

PAGES_PER_EXECUTE = 5  # 5 × 100 постов за запрос: ответ укладывается в лимит размера
RAW_DIR = HERE / "data" / "raw"

EXECUTE_CODE = """
var res = [];
var i = 0;
while (i < %(pages)d) {
  var r = API.wall.get({"owner_id": %(owner)d, "count": 100, "offset": %(offset)d + i * 100});
  res.push(r.items);
  if (r.items.length < 100) { return res; }
  i = i + 1;
}
return res;
"""


def get_salt():
    """Соль для хеширования ID; создаётся один раз и хранится в .env."""
    env = load_env()
    if env.get("HASH_SALT"):
        return env["HASH_SALT"]
    salt = secrets.token_hex(16)
    with open(HERE / ".env", "a", encoding="utf-8") as f:
        f.write(f"\n# Соль для хеширования ID авторов (не менять после начала сбора)\nHASH_SALT={salt}\n")
    return salt


def anon(user_id, salt):
    if not user_id:
        return ""
    return hashlib.sha256(f"{salt}:{user_id}".encode()).hexdigest()[:16]


def slim(post, group, salt):
    """Оставляем только нужное для анализа; авторов обезличиваем."""
    return {
        "post_id": f"{post['owner_id']}_{post['id']}",
        "screen_name": group["screen_name"],
        "city": group["city"],
        "segment": group["segment"],
        "date": datetime.fromtimestamp(post["date"]).isoformat(),
        "text": post.get("text", ""),
        "is_pinned": bool(post.get("is_pinned")),
        "is_ad": bool(post.get("marked_as_ads")),
        "is_repost": bool(post.get("copy_history")),
        "author": anon(post.get("signer_id"), salt),  # подпись автора, если паблик её ставит
        "attachments": sorted({a["type"] for a in post.get("attachments", [])}),
        "comments": post.get("comments", {}).get("count", 0),
        "likes": post.get("likes", {}).get("count", 0),
        "reposts": post.get("reposts", {}).get("count", 0),
        "views": post.get("views", {}).get("count", 0),
    }


def collect_group(token, group, since_ts, until_ts, salt):
    owner = -group["id"]
    posts, seen, offset = [], set(), 0
    while True:
        pages = call("execute", token, code=EXECUTE_CODE % {
            "pages": PAGES_PER_EXECUTE, "owner": owner, "offset": offset})
        items = [p for page in pages for p in (page or [])]
        if not items:
            break
        reached_end = False
        for p in items:
            if p["id"] in seen:  # при сдвиге стены новыми постами страницы перекрываются
                continue
            seen.add(p["id"])
            if p["date"] < since_ts and not p.get("is_pinned"):
                reached_end = True
                continue
            if p["date"] < until_ts:
                posts.append(slim(p, group, salt))
        if reached_end or len(items) < PAGES_PER_EXECUTE * 100:
            break
        offset += PAGES_PER_EXECUTE * 100
    return posts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shortlist", nargs="?", default=str(HERE / "shortlist.csv"))
    ap.add_argument("--since", default="2023-10-01")
    ap.add_argument("--until", default="2026-10-01", help="не включая")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    token = load_env().get("VK_SERVICE_TOKEN")
    if not token:
        sys.exit("В .env не заполнен VK_SERVICE_TOKEN")
    salt = get_salt()
    since_ts = datetime.fromisoformat(args.since).timestamp()
    until_ts = datetime.fromisoformat(args.until).timestamp()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    with open(args.shortlist, encoding="utf-8-sig", newline="") as f:
        shortlist = [r for r in csv.DictReader(f) if r.get("screen_name", "").strip()]
    resp = call("groups.getById", token, group_ids=",".join(r["screen_name"] for r in shortlist))
    ids = {g["screen_name"].lower(): g["id"] for g in resp["groups"]}
    groups = [dict(r, id=ids[r["screen_name"].lower()]) for r in shortlist]

    todo = [g for g in groups if not (RAW_DIR / f"{g['screen_name']}.jsonl").exists()]
    print(f"Пабликов: {len(groups)}, к сбору: {len(todo)}, период {args.since} — {args.until}")

    def run(g):
        posts = collect_group(token, g, since_ts, until_ts, salt)
        tmp = RAW_DIR / f"{g['screen_name']}.jsonl.part"
        with open(tmp, "w", encoding="utf-8") as f:
            for p in sorted(posts, key=lambda p: p["date"]):
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        tmp.replace(RAW_DIR / f"{g['screen_name']}.jsonl")  # файл появляется только целиком
        return len(posts)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run, g): g for g in todo}
        for done, fut in enumerate(as_completed(futures), 1):
            g = futures[fut]
            try:
                print(f"[{done}/{len(todo)}] {g['screen_name']}: {fut.result()} постов", flush=True)
            except VKError as e:
                print(f"[{done}/{len(todo)}] {g['screen_name']}: ОШИБКА {e}", flush=True)

    # покрытие основного шорт-листа — coverage.csv, для прочих списков — отдельный файл
    stem = Path(args.shortlist).stem
    write_coverage(groups, args.since, args.until,
                   "coverage.csv" if stem == "shortlist" else f"coverage_{stem}.csv")


def write_coverage(groups, since, until, filename):
    start, end = datetime.fromisoformat(since), datetime.fromisoformat(until)
    months, y, m = [], start.year, start.month
    while (y, m) < (end.year, end.month):
        months.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)

    out = HERE / "data" / filename
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["screen_name", "city", "segment", "total", "min_month", "months_lt40"] + months)
        for g in groups:
            path = RAW_DIR / f"{g['screen_name']}.jsonl"
            if not path.exists():
                continue
            with open(path, encoding="utf-8") as fh:
                per = Counter(json.loads(line)["date"][:7] for line in fh)
            counts = [per.get(mo, 0) for mo in months]
            w.writerow([g["screen_name"], g["city"], g["segment"], sum(counts), min(counts),
                        sum(c < 40 for c in counts)] + counts)
    print(f"Покрытие по месяцам: {out}")


if __name__ == "__main__":
    main()

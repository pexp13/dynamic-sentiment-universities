"""Проверка out/*.jsonl против входных пачек. Запуск: python check_outputs.py"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
TONES = {-2, -1, 0, 1, 2, "m"}
bad = 0
for src in sorted(list((HERE / "pilot").glob("*.jsonl")) + list((HERE / "sample").glob("*.jsonl"))):
    out = HERE / "out" / f"{src.parent.name}_{src.name}"
    if not out.exists():
        continue
    inp = [json.loads(l) for l in open(src, encoding="utf-8")]
    res = [json.loads(l) for l in open(out, encoding="utf-8") if l.strip()]
    if [d["id"] for d in inp] != [d["id"] for d in res]:
        print(f"{out.name}: id не совпадают со входом или порядок другой"); bad += 1
    sents = {d["id"]: dict(re.findall(r"^(\d+)¶? (.*)$", d["text"], re.M)) for d in inp}
    for r in res:
        prev = (-1, 0)
        for k, seg in enumerate(r.get("s", [])):
            try:
                start, tone, obj = seg
            except ValueError:
                print(f"{out.name} {r['id']}: сегмент {k} не из трёх полей"); bad += 1; continue
            # позиция начала — (предложение, место фразы в нём + 1); несколько границ в одном предложении допустимы
            if isinstance(start, str):
                u, phrase = start.split(":", 1)
                u = int(u)
                at = sents[r["id"]].get(str(u), "").find(phrase.strip())
                if at < 0:
                    print(f"{out.name} {r['id']}: фраза «{phrase}» не найдена в предложении {u}"); bad += 1
                pos = (u, max(at, 0) + 1)
            else:
                u = int(start)
                pos = (u, 0)
            if k == 0 and pos != (0, 0):
                print(f"{out.name} {r['id']}: первый сегмент не с 0"); bad += 1
            if str(u) not in sents[r["id"]]:
                print(f"{out.name} {r['id']}: нет предложения {u}"); bad += 1
            if pos <= prev:
                print(f"{out.name} {r['id']}: начала не возрастают"); bad += 1
            prev = pos
            if tone not in TONES:
                print(f"{out.name} {r['id']}: недопустимый тон {tone!r}"); bad += 1
            if not str(obj).strip():
                print(f"{out.name} {r['id']}: пустой объект"); bad += 1
    print(f"{out.name}: {len(res)} отзывов проверено")
print("ошибок:", bad)
sys.exit(1 if bad else 0)

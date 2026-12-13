"""Готовит самодостаточную папку cloud_v3/ для разметки v3 в облачной сессии Claude Code.

Содержимое:
  TASK.md               — задание сессии (порядок работы, формат, правила);
  v3_instructions.md    — инструкция разметки (копия ../v3_instructions.md);
  pilot/batch_00.jsonl  — 20 отзывов эталона УрФУ (пилот: сверка с эталоном и замер расхода);
  sample/batch_NN.jsonl — стратифицированная выборка «Табитуриента» по позициям, пачки по ~35 тыс. знаков;
  check_outputs.py      — проверка формата выходных файлов out/*.jsonl (запускает сессия);
  out/                  — сюда сессия пишет результаты, по файлу на пачку.
Строка входа: {"id", "n", "text"}, где text — пронумерованные предложения, как в segment_llm.py.

Выборка: все абитуриенты (28) и отчисленные (122), плюс студенты и выпускники до N_TOTAL поровну;
отзывы эталона УрФУ исключены; seed 42.
Запуск: python build_cloud_task.py [--total 400]
"""
import argparse
import csv
import json
import random
import shutil

from segment_llm import numbered, units_of
from vkapi import HERE

ROOT = HERE.parent
OUT = HERE / "cloud_v3"
POS = {"Абитуриент этого вуза": "абитуриент", "Студент этого вуза": "студент",
       "Выпускник этого вуза": "выпускник", "Отчисленный": "отчисленный"}
BATCH_CHARS = 35000

TASK = """# Задание: тональная сегментация отзывов о вузах (v3)

Ты размечаешь русскоязычные отзывы о вузах на тональные сегменты по инструкции `v3_instructions.md`.
Это часть научной работы: важны **согласованность** (одни и те же правила для всех текстов) и **полнота**.

## Порядок работы

1. Прочитай `v3_instructions.md` целиком. Других правил нет — не добавляй своих.
2. **Сначала только пилот**: `pilot/batch_00.jsonl` (20 отзывов). Результат — `out/pilot_batch_00.jsonl`.
   Запусти `python check_outputs.py`, исправь ошибки, закоммить и запушь. **Остановись** и сообщи, что пилот готов:
   пользователь сверит его с эталоном и решит, продолжать ли.
3. Только после явного «продолжай» от пользователя — пачки `sample/batch_NN.jsonl` по порядку,
   результат каждой — `out/sample_batch_NN.jsonl`. После каждых нескольких пачек — `check_outputs.py`, коммит, пуш.
   Если пользователь назвал лимит пачек, остановись на нём.

Можно размечать пачки параллельно субагентами, но **каждому субагенту давай полный текст `v3_instructions.md`**
и одну пачку целиком; не пересказывай инструкцию своими словами.

## Вход

Строка файла — один отзыв: `{"id": "...", "n": <число предложений>, "text": "..."}`.
В `text` предложения пронумерованы: `номер текст`, знак `¶` после номера — начало абзаца.

## Выход

Строка — один отзыв, **в том же порядке, что во входе**:

    {"id": "tab_12345", "s": [[0, -1, "вуз в целом"], [4, 2, "общежитие"], ["7:но деканат", -2, "деканат"]]}

- `s` — список сегментов `[начало, тон, объект]`.
- `начало` — номер предложения (целое), первый сегмент всегда `0`, номера по возрастанию;
  граница внутри предложения — строка `"номер:фраза"`, фраза — точные первые 2–4 слова нового сегмента из этого предложения.
- `тон` — одно из `-2, -1, 0, 1, 2, "m"` («m» — смешанный).
- `объект` — короткая именная группа по-русски, в нижнем регистре.

Не пропускай отзывы. Не меняй текст. Не добавляй пояснений в файлы.

## Проверка

`python check_outputs.py` проверяет: все id на месте и в порядке, начала в пределах числа предложений,
возрастают, первый — 0, тон из допустимых значений, фраза границы найдена в предложении.
"""

CHECK = r'''"""Проверка out/*.jsonl против входных пачек. Запуск: python check_outputs.py"""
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
'''


def write_batches(docs, folder, limit=BATCH_CHARS):
    folder.mkdir(parents=True, exist_ok=True)
    b, size, k = [], 0, 0
    for d in docs:
        if b and size + len(d["text"]) > limit:
            (folder / f"batch_{k:02d}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in b), encoding="utf-8")
            b, size, k = [], 0, k + 1
        b.append(d)
        size += len(d["text"])
    if b:
        (folder / f"batch_{k:02d}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in b), encoding="utf-8")
        k += 1
    return k


def as_input(doc_id, text):
    u = units_of(text)
    return {"id": doc_id, "n": len(u), "text": numbered(text, u)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=400)
    a = ap.parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "out").mkdir(parents=True)
    (OUT / "out" / ".gitkeep").write_text("")

    urfu = list(csv.DictReader(open(ROOT / "tabiturient_parser" / "urfu_reviews.csv", encoding="utf-8-sig")))
    pilot = [as_input(r["id"], r["text"]) for r in urfu[:20]]
    write_batches(pilot, OUT / "pilot", limit=10**9)  # пилот — один файл

    gold_ids = {f"tab_{r['id']}" for r in urfu} | {r["id"] for r in urfu}
    tab = [json.loads(l) for l in open(HERE / "data" / "tabiturient_clean.jsonl", encoding="utf-8")]
    by_pos = {}
    for d in tab:
        p = POS.get(d["status"])
        if p and d["id"] not in gold_ids:
            by_pos.setdefault(p, []).append(d)
    rnd = random.Random(42)
    take = by_pos["абитуриент"] + by_pos["отчисленный"]
    rest = max(0, a.total - len(take))
    for p in ("студент", "выпускник"):
        take += rnd.sample(by_pos[p], min(rest // 2, len(by_pos[p])))
    rnd.shuffle(take)
    sample = [as_input(d["id"], d["text"]) for d in take]
    n_batches = write_batches(sample, OUT / "sample")

    (OUT / "TASK.md").write_text(TASK, encoding="utf-8")
    shutil.copy(HERE / "v3_instructions.md", OUT / "v3_instructions.md")
    (OUT / "check_outputs.py").write_text(CHECK, encoding="utf-8")
    (OUT / "positions.json").write_text(json.dumps({d["id"]: POS[d["status"]] for d in take}, ensure_ascii=False), encoding="utf-8")
    chars = sum(len(d["text"]) for d in sample)
    from collections import Counter
    print(f"пилот: 20 отзывов; выборка: {len(sample)} отзывов, {n_batches} пачек, {chars:,} знаков; "
          f"по позициям: {dict(Counter(POS[d['status']] for d in take))}")


if __name__ == "__main__":
    main()

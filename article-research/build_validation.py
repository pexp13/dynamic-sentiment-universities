"""Собирает validate.html — автономную страницу ручной проверки (шаг 6).

Выборка (seed 42): «Табитуриент» по статусам и ВК по статусам; текст показан
сегментами v4 (TextTiling). Предсказания моделей на странице НЕ показываются —
разметка вслепую. Для каждого сегмента: тон, ошибка границы, тема (объект оценки);
подсвеченные маркеры можно кликом пометить как ложное срабатывание. Для текста:
тип финала, для ВК — жанр и верность статуса. Состояние — в localStorage,
экспорт и импорт — JSON (validation.json), его читает score_validation.py.

Стиль — как у ../segments/annotator.html.
Запуск: python build_validation.py [--tab 60 --vk 40]
"""
import argparse
import json
import random

from markers import COMPILED
from segment import THEMES
from vkapi import HERE

TAB_QUOTA = {"Студент этого вуза": 0.35, "Выпускник этого вуза": 0.30, "Отчисленный": 0.20,
             "Некто": 0.08, "Абитуриент этого вуза": 0.07}
VK_QUOTA = {"абитуриент": 0.40, "студент": 0.35, None: 0.25}
CLOSINGS = ["смягчение / позитивный итог", "негатив до конца", "ирония", "совет / обращение к читателю",
            "нейтральный итог", "нет финала (обрыв, вопрос)"]
GENRES = ["оценка / рассказ", "вопрос", "просьба", "объявление", "другое"]
GROUP_COLORS = {"мы": "#2a78d6", "они": "#8a4fd0", "вы": "#0f8a8a", "я": "#6b6a64",
                "свои_слова": "#c06a00", "офиц_слова": "#52514e", "чужие_слова": "#b0306a",
                "личный_опыт": "#2f7d32", "хеджи": "#7a6a00", "интенсификаторы": "#d03b3b",
                "мат": "#000000", "советы": "#0b6bcb"}


def stratified(rows, field, quota, n, rng):
    out = []
    for value, share in quota.items():
        pool = [r for r in rows if r.get(field) == value]
        out += rng.sample(pool, min(len(pool), round(n * share)))
    return out


def marker_spans(text):
    low = text.lower()
    spans = []
    for g, p in COMPILED.items():
        if g in GROUP_COLORS:
            spans += [[m.start(), m.end(), g] for m in p.finditer(low)]
    spans.sort()
    clean, last = [], -1   # без пересечений: оставляем первый
    for s in spans:
        if s[0] >= last:
            clean.append(s)
            last = s[1]
    return clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tab", type=int, default=60)
    ap.add_argument("--vk", type=int, default=40)
    args = ap.parse_args()
    rng = random.Random(42)

    tab = [json.loads(l) for l in open(HERE / "data" / "tabiturient_clean.jsonl", encoding="utf-8")]
    vk = [json.loads(l) for l in open(HERE / "data" / "vk_labeled.jsonl", encoding="utf-8")]
    vk = [p for p in vk if p["vuz"] and p["n_sent"] >= 3]   # без сетевых
    docs = stratified(tab, "status", TAB_QUOTA, args.tab, rng) + stratified(vk, "status", VK_QUOTA, args.vk, rng)
    rng.shuffle(docs)
    wanted = {d["id"] for d in docs}

    segs = {}
    for line in open(HERE / "data" / "segments.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d["method"] == "v4" and d["doc_id"] in wanted:
            segs[d["doc_id"]] = d["segments"]

    data = []
    for d in docs:
        data.append({
            "id": d["id"], "source": d["source"], "vuz": d["vuz"],
            "status": d.get("status") or "", "date": d["date"][:10],
            "segs": [{"t": s["text"], "theme": s["theme"], "m": marker_spans(s["text"])}
                     for s in segs[d["id"]]],
        })
    n_segs = sum(len(d["segs"]) for d in data)
    cfg = {"themes": [t for t, _ in THEMES] + ["Прочее"], "closings": CLOSINGS, "genres": GENRES,
           "colors": GROUP_COLORS}
    payload = json.dumps({"docs": data, "cfg": cfg}, ensure_ascii=False,
                         separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", payload)
    (HERE / "validate.html").write_text(html, encoding="utf-8")
    print(f"validate.html: {len(data)} текстов ({sum(d['source'] == 'tabiturient' for d in data)} Табитуриент, "
          f"{sum(d['source'] == 'vk' for d in data)} ВК), {n_segs} сегментов")


TEMPLATE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Проверка сегментов</title>
<style>
:root{
  --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink-2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --border:rgba(11,11,11,.10); --acc:#2a78d6;
  --pos:#0ca30c; --neg:#d03b3b; --mix:#ec835a; --neu:#898781;
  --pos-bg:rgba(12,163,12,.10); --neg-bg:rgba(208,59,59,.10);
  --mix-bg:rgba(236,131,90,.13); --neu-bg:rgba(137,135,129,.12); --seg-alt:rgba(42,120,214,.06);
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --page:#0d0d0d; --surface:#1a1a19; --ink:#fff; --ink-2:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --border:rgba(255,255,255,.10); --acc:#3987e5;
  --pos-bg:rgba(12,163,12,.20); --neg-bg:rgba(208,59,59,.20);
  --mix-bg:rgba(236,131,90,.18); --neu-bg:rgba(137,135,129,.18); --seg-alt:rgba(57,135,229,.10);
}}
:root[data-theme="dark"]{
  --page:#0d0d0d; --surface:#1a1a19; --ink:#fff; --ink-2:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --border:rgba(255,255,255,.10); --acc:#3987e5;
  --pos-bg:rgba(12,163,12,.20); --neg-bg:rgba(208,59,59,.20);
  --mix-bg:rgba(236,131,90,.18); --neu-bg:rgba(137,135,129,.18); --seg-alt:rgba(57,135,229,.10);
}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:16px 16px 60px;display:flex;flex-direction:column;gap:12px}
h1{font-size:18px;font-weight:650;margin:0}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.bar .sp{flex:1}
select,button{background:var(--surface);color:var(--ink);border:1px solid var(--grid);border-radius:6px;padding:6px 10px;font:inherit}
button{cursor:pointer} button:hover{border-color:var(--muted)}
button.primary{border-color:var(--acc);color:var(--acc);font-weight:600}
:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.meta{color:var(--ink-2);font-size:13px;display:flex;flex-wrap:wrap;gap:4px 14px}
.progress{font-variant-numeric:tabular-nums}
details{font-size:13px;color:var(--ink-2);background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:8px 12px}
details summary{cursor:pointer;font-weight:600;color:var(--ink)}
.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px 16px;display:flex;flex-direction:column;gap:10px}
.seg{border:1px solid var(--grid);border-radius:8px;padding:10px 12px;display:flex;flex-direction:column;gap:8px}
.seg.t-pos2{background:var(--pos-bg)}
.seg.t-pos1{background:color-mix(in srgb, var(--pos-bg) 45%, transparent)}
.seg.t-neu{background:var(--neu-bg)}
.seg.t-neg1{background:color-mix(in srgb, var(--neg-bg) 45%, transparent)}
.seg.t-neg2{background:var(--neg-bg)}
.seg.t-mixed{background:var(--mix-bg)}
.seg .num{font-size:11px;color:var(--muted);font-variant-numeric:tabular-nums}
.seg .txt{white-space:pre-wrap}
.mk{border-bottom:2px solid;cursor:pointer;border-radius:2px}
.mk.off{text-decoration:line-through;opacity:.45;border-bottom-style:dotted}
.row{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.tbtn{font-size:12px;padding:2px 10px;border-radius:99px;border:1px solid var(--grid);background:var(--surface);color:var(--ink-2);cursor:pointer}
.tbtn.sel-pos2{background:var(--pos-bg);border-color:var(--pos);color:var(--ink);font-weight:600}
.tbtn.sel-pos1{background:color-mix(in srgb, var(--pos-bg) 45%, transparent);border-color:var(--pos);color:var(--ink);font-weight:600;border-style:dashed}
.tbtn.sel-neu{background:var(--neu-bg);border-color:var(--neu);color:var(--ink);font-weight:600}
.tbtn.sel-neg1{background:color-mix(in srgb, var(--neg-bg) 45%, transparent);border-color:var(--neg);color:var(--ink);font-weight:600;border-style:dashed}
.tbtn.sel-neg2{background:var(--neg-bg);border-color:var(--neg);color:var(--ink);font-weight:600}
.tbtn.sel-mixed{background:var(--mix-bg);border-color:var(--mix);color:var(--ink);font-weight:600}
.tbtn.sel{border-color:var(--acc);color:var(--acc);font-weight:600}
label{font-size:12.5px;color:var(--ink-2);display:inline-flex;gap:5px;align-items:center;cursor:pointer}
select.small{font-size:12.5px;padding:2px 6px}
.legend{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:12px}
.legend span{border-bottom:2px solid;padding:0 2px}
.chip{display:inline-flex;padding:0 8px;border-radius:99px;font-size:12px;font-weight:600;background:var(--seg-alt)}
.warn{color:var(--neg);font-size:13px}
</style></head>
<body><div class="wrap">
<div class="bar"><h1>Проверка сегментов</h1><span class="sp"></span>
  <span class="progress" id="prog"></span>
  <button id="theme" title="Тема">◐</button>
</div>
<details><summary>Как размечать</summary>
<p>Текст уже разрезан на сегменты автоматически (TextTiling). Предсказания моделей скрыты.</p>
<ol>
<li><b>Тон</b> каждого сегмента по шкале −2 (негатив), −1 (скорее негатив), 0 (нейтрал), +1 (скорее позитив), +2 (позитив) или «смешанный» — как его воспринимает читатель.</li>
<li><b>Граница</b>: «склеить с предыдущим», если сегмент продолжает тот же объект и тон; «внутри нужна граница», если в сегменте два разных объекта или тона.</li>
<li><b>Тема</b> — объект оценки; подставлена автоматически, поправьте, если неверна.</li>
<li><b>Маркеры</b> подчёркнуты цветом группы. Клик — пометить ложное срабатывание (зачеркнётся), повторный клик — вернуть.</li>
<li><b>Финал текста</b> и, для ВК, <b>жанр</b> и <b>верен ли статус</b>.</li>
</ol>
<p>Всё сохраняется в браузере автоматически. В конце — «Экспорт JSON», файл <code>validation.json</code> положить в папку <code>article-research</code>.</p>
<div class="legend" id="legend"></div>
</details>
<div class="bar">
  <button id="prev">← Назад</button>
  <select id="jump"></select>
  <button id="next" class="primary">Дальше →</button>
  <span class="sp"></span>
  <button id="exp">Экспорт JSON</button>
  <label><input type="file" id="imp" accept=".json" hidden><span class="tbtn">Импорт JSON</span></label>
</div>
<div class="meta" id="meta"></div>
<div class="card" id="docbox"></div>
</div>
<script>
const D = __DATA__;
const docs = D.docs, cfg = D.cfg;
const KEY = "validation-v1";
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { state = {}; }
const OLD_TONE = {positive:"pos2", negative:"neg2", neutral:"neu"};
for (const d of Object.values(state)) for (const x of d.segs || []) if (OLD_TONE[x.tone]) x.tone = OLD_TONE[x.tone];
let cur = 0;
try { cur = +localStorage.getItem(KEY + "-cur") || 0; } catch (e) {}
const TONES = [["neg2","−2"],["neg1","−1"],["neu","0"],["pos1","+1"],["pos2","+2"],["mixed","смешанный"]];

function save(){ try { localStorage.setItem(KEY, JSON.stringify(state)); localStorage.setItem(KEY+"-cur", cur); } catch(e){} renderProgress(); }
function st(doc){ return state[doc.id] ||= {segs: doc.segs.map(s => ({tone:null, merge:false, split:false, theme:s.theme, off:[]})), closing:null, genre:null, statusOk:null}; }
function done(doc){ const s = state[doc.id]; if(!s) return false;
  if (s.segs.some(x => !x.tone) || !s.closing) return false;
  if (doc.source === "vk" && (!s.genre || (doc.status && s.statusOk === null))) return false;
  return true; }
function esc(t){ return t.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }

function renderProgress(){
  const n = docs.filter(done).length;
  const segs = docs.reduce((a,d) => a + d.segs.length, 0);
  const segDone = docs.reduce((a,d) => a + (state[d.id] ? state[d.id].segs.filter(x => x.tone).length : 0), 0);
  document.getElementById("prog").textContent = `текстов ${n}/${docs.length} · сегментов ${segDone}/${segs}`;
  const j = document.getElementById("jump");
  j.innerHTML = docs.map((d,i) => `<option value="${i}" ${i===cur?"selected":""}>${done(d)?"✓":"·"} ${i+1}. ${d.source==="vk"?"ВК":"Таб"} · ${esc(d.status||"без статуса")}</option>`).join("");
}

function segHtml(seg, i, s){
  let html = "", pos = 0;
  seg.m.forEach((m, k) => {
    html += esc(seg.t.slice(pos, m[0]));
    const off = s.off.includes(k);
    html += `<span class="mk${off?" off":""}" data-k="${k}" title="${m[2]}${off?" — ложное":""}" style="border-color:${cfg.colors[m[2]]}">${esc(seg.t.slice(m[0], m[1]))}</span>`;
    pos = m[1];
  });
  html += esc(seg.t.slice(pos));
  return html;
}

function render(){
  const doc = docs[cur], s = st(doc);
  document.getElementById("meta").innerHTML =
    `<span class="chip">${doc.source==="vk"?"ВКонтакте":"Табитуриент"}</span><span>${esc(doc.vuz||"")}</span>` +
    `<span>статус: <b>${esc(doc.status||"не найден")}</b></span><span>${doc.date}</span><span>${doc.segs.length} сегм.</span>`;
  const box = document.getElementById("docbox");
  box.innerHTML = doc.segs.map((seg, i) => {
    const x = s.segs[i];
    return `<div class="seg ${x.tone?"t-"+x.tone:""}" data-i="${i}">
      <div class="row"><span class="num">#${i+1}</span>
        ${TONES.map(([v,l]) => `<button class="tbtn ${x.tone===v?"sel-"+v:""}" data-act="tone" data-v="${v}">${l}</button>`).join("")}
        <span class="sp" style="flex:1"></span>
        ${i>0?`<label><input type="checkbox" data-act="merge" ${x.merge?"checked":""}>склеить с предыдущим</label>`:""}
        <label><input type="checkbox" data-act="split" ${x.split?"checked":""}>внутри нужна граница</label>
        <select class="small" data-act="theme">${cfg.themes.map(t => `<option ${t===x.theme?"selected":""}>${t}</option>`).join("")}</select>
      </div>
      <div class="txt">${segHtml(seg, i, x)}</div></div>`;
  }).join("") +
  `<div class="seg"><div class="row"><b>Финал текста:</b>${cfg.closings.map(c => `<button class="tbtn ${s.closing===c?"sel":""}" data-act="closing" data-v="${esc(c)}">${c}</button>`).join("")}</div>
   ${doc.source==="vk" ? `<div class="row"><b>Жанр:</b>${cfg.genres.map(g => `<button class="tbtn ${s.genre===g?"sel":""}" data-act="genre" data-v="${g}">${g}</button>`).join("")}</div>` : ""}
   ${doc.source==="vk" && doc.status ? `<div class="row"><b>Статус «${esc(doc.status)}» верен?</b>
      <button class="tbtn ${s.statusOk===true?"sel":""}" data-act="statusOk" data-v="1">да</button>
      <button class="tbtn ${s.statusOk===false?"sel":""}" data-act="statusOk" data-v="0">нет</button></div>` : ""}
   ${done(doc)?"":`<div class="warn">Не всё размечено: тон каждого сегмента и финал${doc.source==="vk"?", жанр"+(doc.status?", статус":""):""}.</div>`}
  </div>`;
  renderProgress();
  window.scrollTo({top:0});
}

document.getElementById("docbox").addEventListener("click", e => {
  const doc = docs[cur], s = st(doc);
  const mk = e.target.closest(".mk");
  if (mk) { const i = +mk.closest(".seg").dataset.i, k = +mk.dataset.k, off = s.segs[i].off;
    off.includes(k) ? off.splice(off.indexOf(k), 1) : off.push(k); save(); render(); return; }
  const b = e.target.closest("[data-act]"); if (!b || b.tagName === "SELECT" || b.type === "checkbox") return;
  const act = b.dataset.act, v = b.dataset.v;
  if (act === "tone") { const i = +b.closest(".seg").dataset.i; s.segs[i].tone = s.segs[i].tone === v ? null : v; }
  else if (act === "closing") s.closing = s.closing === v ? null : v;
  else if (act === "genre") s.genre = s.genre === v ? null : v;
  else if (act === "statusOk") s.statusOk = v === "1";
  save(); render();
});
document.getElementById("docbox").addEventListener("change", e => {
  const el = e.target, act = el.dataset.act; if (!act) return;
  const s = st(docs[cur]), i = +el.closest(".seg").dataset.i;
  if (act === "theme") s.segs[i].theme = el.value; else s.segs[i][act] = el.checked;
  save(); if (act !== "theme") render();
});
document.getElementById("prev").onclick = () => { if (cur > 0) { cur--; save(); render(); } };
document.getElementById("next").onclick = () => { if (cur < docs.length - 1) { cur++; save(); render(); } };
document.getElementById("jump").onchange = e => { cur = +e.target.value; save(); render(); };
document.addEventListener("keydown", e => { if (e.target.tagName === "SELECT") return;
  if (e.key === "ArrowRight" && e.altKey) document.getElementById("next").click();
  if (e.key === "ArrowLeft" && e.altKey) document.getElementById("prev").click(); });
document.getElementById("exp").onclick = () => {
  const out = {exported: new Date().toISOString(), docs: docs.map(d => ({id: d.id, source: d.source, status: d.status, done: done(d), ...st(d)}))};
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
  a.download = "validation.json"; a.click();
};
document.getElementById("imp").onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  try { const j = JSON.parse(await f.text());
    j.docs.forEach(d => { const {id, segs, closing, genre, statusOk} = d; if (docs.some(x => x.id === id)) state[id] = {segs, closing, genre, statusOk}; });
    save(); render(); } catch (err) { alert("Не удалось прочитать файл: " + err.message); }
};
const themeBtn = document.getElementById("theme");
themeBtn.onclick = () => { const r = document.documentElement;
  const dark = r.dataset.theme ? r.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  r.dataset.theme = dark ? "light" : "dark"; try { localStorage.setItem(KEY+"-theme", r.dataset.theme); } catch(e){} };
try { const t = localStorage.getItem(KEY+"-theme"); if (t) document.documentElement.dataset.theme = t; } catch(e){}
document.getElementById("legend").innerHTML = Object.entries(cfg.colors).map(([g,c]) => `<span style="border-color:${c}">${g}</span>`).join("");
if (cur >= docs.length) cur = 0;
render();
</script></body></html>
"""

if __name__ == "__main__":
    main()

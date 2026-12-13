# -*- coding: utf-8 -*-
"""Собирает annotator.html — автономный разметчик тональных сегментов.

Единицы: предложения razdel, дополнительно разрезанные по границам абзацев
(чтобы каждая граница абзаца была стыком единиц). Разметка: клик по стыку —
граница сегмента; двойной клик по слову — граница внутри предложения; тон и
объект — в правой панели. Состояние в localStorage, экспорт — CSV в схеме
segments_v*.csv (+ резервная копия JSON).
"""
import csv
import json
import re

from razdel import sentenize

PAR_RE = re.compile(r"\n\s*\n")


def units_of(text):
    """[(start, end)] — предложения внутри абзацев + флаг начала абзаца."""
    units, parstart = [], []
    pos = 0
    paragraphs = []
    for m in PAR_RE.finditer(text):
        paragraphs.append((pos, m.start()))
        pos = m.end()
    paragraphs.append((pos, len(text)))
    for pstart, pend in paragraphs:
        chunk = text[pstart:pend]
        if not chunk.strip():
            continue
        first = True
        for s in sentenize(chunk):
            if not s.text.strip():
                continue
            units.append((pstart + s.start, pstart + s.stop))
            parstart.append(first)
            first = False
    return units, parstart


with open("../tabiturient_parser/urfu_reviews.csv", encoding="utf-8-sig") as f:
    reviews = list(csv.DictReader(f))

data = []
for r in reviews:
    units, parstart = units_of(r["text"])
    data.append({
        "id": r["id"], "label": r["sentiment"], "inst": r["institute"],
        "len": len(r["text"]), "text": r["text"],
        "units": [[s, e] for s, e in units], "par": parstart,
    })

payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

# предразметка LLM (границы, тон, объект) — стартовое состояние для отзывов, которых человек ещё не касался
try:
    with open("pre_annotation_llm.json", encoding="utf-8") as f:
        pre = json.load(f)
except FileNotFoundError:
    pre = {}
pre_payload = json.dumps(pre, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

html = """<meta charset="utf-8">
<title>Разметчик тональных сегментов</title>
<style>
:root{
  --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink-2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --border:rgba(11,11,11,.10); --acc:#2a78d6;
  --pos:#0ca30c; --neg:#d03b3b; --mix:#ec835a; --neu:#898781;
  --pos-bg:rgba(12,163,12,.10); --neg-bg:rgba(208,59,59,.10);
  --mix-bg:rgba(236,131,90,.13); --neu-bg:rgba(137,135,129,.12);
  --seg-alt:rgba(42,120,214,.06);
}
@media (prefers-color-scheme: dark){:root{
  --page:#0d0d0d; --surface:#1a1a19; --ink:#fff; --ink-2:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --border:rgba(255,255,255,.10); --acc:#3987e5;
  --pos-bg:rgba(12,163,12,.20); --neg-bg:rgba(208,59,59,.20);
  --mix-bg:rgba(236,131,90,.18); --neu-bg:rgba(137,135,129,.18);
  --seg-alt:rgba(57,135,229,.10);
}}
:root[data-theme="dark"]{
  --page:#0d0d0d; --surface:#1a1a19; --ink:#fff; --ink-2:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --border:rgba(255,255,255,.10); --acc:#3987e5;
  --pos-bg:rgba(12,163,12,.20); --neg-bg:rgba(208,59,59,.20);
  --mix-bg:rgba(236,131,90,.18); --neu-bg:rgba(137,135,129,.18);
  --seg-alt:rgba(57,135,229,.10);
}
:root[data-theme="light"]{
  --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink-2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --border:rgba(11,11,11,.10); --acc:#2a78d6;
  --pos:#0ca30c; --neg:#d03b3b; --mix:#ec835a; --neu:#898781;
  --pos-bg:rgba(12,163,12,.10); --neg-bg:rgba(208,59,59,.10);
  --mix-bg:rgba(236,131,90,.13); --neu-bg:rgba(137,135,129,.12);
  --seg-alt:rgba(42,120,214,.06);
}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);
  font:14px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1500px;margin:0 auto;padding:16px 20px 40px;display:flex;flex-direction:column;gap:12px}
h1{font-size:18px;font-weight:650;margin:0}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.bar .sp{flex:1}
select,button,input[type=text]{background:var(--surface);color:var(--ink);
  border:1px solid var(--grid);border-radius:6px;padding:6px 10px;font:inherit}
button{cursor:pointer}
button:hover{border-color:var(--muted)}
button.primary{border-color:var(--acc);color:var(--acc);font-weight:600}
select:focus-visible,button:focus-visible,input:focus-visible{outline:2px solid var(--acc);outline-offset:1px}
.meta{color:var(--ink-2);font-size:13px;display:flex;flex-wrap:wrap;gap:4px 14px;align-items:center}
.progress{font-variant-numeric:tabular-nums}
details{font-size:13px;color:var(--ink-2);background:var(--surface);
  border:1px solid var(--border);border-radius:8px;padding:8px 12px}
details summary{cursor:pointer;font-weight:600;color:var(--ink)}
.main{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(300px,1fr);gap:12px;align-items:start}
@media (max-width:900px){.main{grid-template-columns:1fr}}
.text,.segs{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.text{max-height:78vh;overflow-y:auto}
/* запас снизу: конец отзыва можно прокрутить выше нижнего края панели */
.text::after{content:"";display:block;height:30vh}
.segs{max-height:78vh;overflow-y:auto;display:flex;flex-direction:column;gap:8px}
.segs::after{content:"";flex:0 0 20vh}
.text p{margin:0 0 2px}
.pargap{display:block;width:100%;height:14px;margin:2px 0;border:none;background:transparent;
  cursor:pointer;position:relative}
.pargap::before{content:"";position:absolute;left:0;right:0;top:6px;height:2px;
  border-top:2px dashed var(--grid)}
.pargap:hover::before{border-color:var(--acc)}
.pargap.on::before{border-top:3px solid var(--neg)}
.gap{display:inline-block;width:14px;text-align:center;color:var(--muted);cursor:pointer;
  border-radius:3px;user-select:none}
.gap:hover{background:var(--seg-alt);color:var(--acc)}
.gap.on{color:var(--neg);font-weight:700}
.u{border-radius:3px;padding:0 1px}
.u.alt{background:var(--seg-alt)}
.u.tone-pos2{background:var(--pos-bg)}
.u.tone-pos1{background:color-mix(in srgb, var(--pos-bg) 45%, transparent)}
.u.tone-neu{background:var(--neu-bg)}
.u.tone-neg1{background:color-mix(in srgb, var(--neg-bg) 45%, transparent)}
.u.tone-neg2{background:var(--neg-bg)}
.u.tone-mixed{background:var(--mix-bg)}
.u.hlseg{outline:2px solid var(--acc)}
.w{cursor:text}
.seg-item{border:1px solid var(--grid);border-radius:8px;padding:8px 10px;display:flex;
  flex-direction:column;gap:6px}
.seg-item.hl{border-color:var(--acc);box-shadow:0 0 0 1px var(--acc) inset}
.seg-item .prev{font-size:12.5px;color:var(--ink-2)}
.seg-item .prev .full{display:none}
.seg-item:hover .prev .short{display:none}
.seg-item:hover .prev .full{display:inline}
.u.hov{background-image:linear-gradient(var(--seg-alt),var(--seg-alt));box-shadow:0 0 0 1px var(--acc)}
.seg-item .num{font-size:11px;color:var(--muted);font-variant-numeric:tabular-nums;display:flex;align-items:center;gap:6px}
.xbtn{margin-left:auto;font-size:12px;line-height:1;padding:3px 8px;border-radius:99px;border:1px solid var(--grid);
  background:var(--surface);color:var(--muted);cursor:pointer}
.xbtn:hover{border-color:var(--neg);color:var(--neg)}
.tones{display:flex;gap:4px;flex-wrap:wrap}
.tbtn{font-size:12px;padding:2px 9px;border-radius:99px;border:1px solid var(--grid);
  background:var(--surface);color:var(--ink-2);cursor:pointer}
.tbtn.sel-pos2{background:var(--pos-bg);border-color:var(--pos);color:var(--ink);font-weight:600}
.tbtn.sel-pos1{background:color-mix(in srgb, var(--pos-bg) 45%, transparent);border-color:var(--pos);color:var(--ink);font-weight:600;border-style:dashed}
.tbtn.sel-neu{background:var(--neu-bg);border-color:var(--neu);color:var(--ink);font-weight:600}
.tbtn.sel-neg1{background:color-mix(in srgb, var(--neg-bg) 45%, transparent);border-color:var(--neg);color:var(--ink);font-weight:600;border-style:dashed}
.tbtn.sel-neg2{background:var(--neg-bg);border-color:var(--neg);color:var(--ink);font-weight:600}
.tbtn.sel-mixed{background:var(--mix-bg);border-color:var(--mix);color:var(--ink);font-weight:600}
.seg-item input{width:100%;font-size:13px;padding:4px 8px}
.chip{display:inline-flex;align-items:center;gap:5px;padding:0 8px;border-radius:99px;
  font-size:12px;font-weight:600;background:var(--seg-alt)}
.warn{color:var(--neg);font-size:13px}
label.done{display:inline-flex;gap:6px;align-items:center;cursor:pointer}
</style>
<div class="wrap">
<h1>Разметчик тональных сегментов</h1>
<details>
<summary>Как размечать</summary>
<p>Сегмент — относительно автономный фрагмент с единством объекта оценки и относительной
однородностью тональной окраски.</p>
<ul>
<li><b>Клик по маркеру «·» между предложениями</b> — поставить/снять границу (красный «▪» = граница).</li>
<li><b>Клик по пунктирной линии между абзацами</b> — граница по абзацу (сплошная красная = стоит).</li>
<li><b>Двойной клик по слову</b> — граница внутри предложения, перед этим словом (снять — так же).</li>
<li>Справа — сегменты текущего отзыва: тон по шкале −2…+2 или «смешанный» (кнопки) и объект оценки (поле). Удобно в два прохода:
сначала границы всех отзывов, потом тона и объекты.</li>
<li>Отзывы, которые вы ещё не трогали, открываются с <b>предразметкой LLM</b> (границы, тон, объект) — её нужно проверить и поправить, затем отметить «готово». Уже начатые вами отзывы не перезаписываются.</li>
<li><b>↺ Предразметка</b> — заменить разметку текущего отзыва предразметкой LLM (например, для отзыва, начатого вручную).</li>
<li><b>✕ склеить с предыдущим</b> в карточке сегмента справа — убрать границу перед ним (если граница поставлена случайно).</li>
<li><b>↶ Отменить</b> или Ctrl+Z — откатить последнее действие (границу, тон, объект, «готово»). История живёт до перезагрузки страницы.</li>
<li>Всё сохраняется в браузере автоматически. Периодически жмите <b>Резервная копия</b> —
скачается JSON; его же можно загрузить обратно на другом компьютере.</li>
<li>Закончили отзыв — отметьте «готово», счётчик сверху. <b>Экспорт CSV</b> — итоговый файл
segments_v7_human.csv.</li>
</ul>
</details>
<div class="bar">
  <button class="nav" id="prev">←</button>
  <select id="pick"></select>
  <button class="nav" id="next">→</button>
  <label class="done"><input type="checkbox" id="done"> готово</label>
  <span class="sp"></span>
  <span class="progress" id="progress"></span>
  <button id="undo" disabled title="Ctrl+Z">↶ Отменить</button>
  <button id="loadpre" title="заменить разметку этого отзыва предразметкой LLM">↺ Предразметка</button>
  <button id="backup">Резервная копия</button>
  <button id="restore">Загрузить JSON</button>
  <input type="file" id="restoreFile" accept=".json" hidden>
  <button class="primary" id="export">Экспорт CSV</button>
</div>
<div class="meta" id="meta"></div>
<div class="main">
  <div class="text" id="text"></div>
  <div class="segs" id="segs"></div>
</div>
</div>
<script>
const DATA = __PAYLOAD__;
const PRE = __PRE__;
const TONES = ["neg2","neg1","neu","pos1","pos2","mixed"];
const TONE_RU = {neg2:"−2 негатив", neg1:"−1 скорее негатив", neu:"0 нейтрально", pos1:"+1 скорее позитив", pos2:"+2 позитив", mixed:"смешанный"};
const TONE_NUM = {neg2:"-2", neg1:"-1", neu:"0", pos1:"+1", pos2:"+2", mixed:"mixed"};
const LS_KEY = "segm-annotator-v1";
const byId = Object.fromEntries(DATA.map(r=>[r.id,r]));
const order = DATA.map(r=>r.id);

let S = {};
try{ S = JSON.parse(localStorage.getItem(LS_KEY)) || {}; }catch(e){ S = {}; }
// старая шкала (позитив/негатив/нейтрально) → −2…+2
const OLD_TONE = {positive:"pos2", negative:"neg2", neutral:"neu"};
for(const r of Object.values(S)) for(const a of Object.values(r.attrs||{})) if(OLD_TONE[a.tone]) a.tone = OLD_TONE[a.tone];
function st(rid){
  const blank = s => !s || (!s.done && !s.bounds.length && !Object.values(s.attrs||{}).some(a=>a && (a.tone||a.obj)));
  if(blank(S[rid])) S[rid] = PRE[rid] ? JSON.parse(JSON.stringify(PRE[rid])) : {bounds:[], attrs:{}, done:false};
  return S[rid];
}
function save(){ localStorage.setItem(LS_KEY, JSON.stringify(S)); renderProgress(); }

// -------- отмена: снимок отзыва перед каждым изменением
const UNDO = [];
function snap(rid){
  UNDO.push({rid, s: JSON.stringify(st(rid))});
  if(UNDO.length > 300) UNDO.shift();
  document.getElementById("undo").disabled = false;
}
function undo(){
  const u = UNDO.pop();
  if(!u) return;
  S[u.rid] = JSON.parse(u.s);
  cur = u.rid;
  document.getElementById("undo").disabled = !UNDO.length;
  save(); render();
}

let cur = order[0];
const pick = document.getElementById("pick");
function fillPick(){
  pick.innerHTML = "";
  for(const rid of order){
    const r = byId[rid], done = S[rid] && S[rid].done;
    const o = document.createElement("option");
    o.value = rid;
    o.textContent = `${done?"✓ ":""}#${rid} · ${r.len} симв. · ${r.inst||"—"}`;
    pick.append(o);
  }
  pick.value = cur;
}
function esc(s){return s.replace(/&/g,"&amp;").replace(/</g,"&lt;")}

function segStarts(rid){
  return [0, ...st(rid).bounds.slice().sort((a,b)=>a-b)];
}
function segOf(rid, off){
  const ss = segStarts(rid);
  let k = 0;
  for(let i=0;i<ss.length;i++) if(off >= ss[i]) k = i;
  return k;
}
function toggleBound(rid, o){
  snap(rid);
  const b = st(rid).bounds, i = b.indexOf(o);
  if(i>=0){ b.splice(i,1); delete st(rid).attrs[o]; }
  else b.push(o);
  save(); render();
}

function render(){
  fillPick();
  const r = byId[cur], sst = st(cur);
  document.getElementById("done").checked = !!sst.done;
  document.getElementById("meta").innerHTML =
    `<strong>#${r.id}</strong> <span>${esc(r.inst||"—")}</span>`+
    `<span>${r.len} символов</span><span>${r.units.length} предложений</span>`+
    `<span class="chip">сегментов: ${segStarts(cur).length}</span>`+
    (sst.pre ? `<span class="chip">предразметка LLM${sst.done?"":" · не проверено"}</span>` : "");
  renderText(); renderSegs(); renderProgress();
}

function renderText(){
  hovK = null;
  const r = byId[cur], T = r.text, bounds = new Set(st(cur).bounds);
  const ss = segStarts(cur);
  // display-единицы: юниты, дорезанные по внутриюнитным границам
  const parts = [];
  r.units.forEach(([s,e],ui)=>{
    const inner = [...bounds].filter(o=>o>s && o<e).sort((a,b)=>a-b);
    const cuts = [s, ...inner, e];
    for(let k=0;k<cuts.length-1;k++)
      parts.push({s:cuts[k], e:cuts[k+1], par:r.par[ui] && k===0});
  });
  let html = "", open = false;
  parts.forEach((p,i)=>{
    if(p.par){
      if(open){ html += "</p>"; open = false; }
      if(i>0) html += `<button class="pargap${bounds.has(p.s)?" on":""}" data-o="${p.s}"
        title="граница по абзацу"></button>`;
      html += "<p>"; open = true;
    }else if(i>0){
      html += `<span class="gap${bounds.has(p.s)?" on":""}" data-o="${p.s}"
        title="граница между предложениями">${bounds.has(p.s)?"▪":"·"}</span>`;
    }
    const k = segOf(cur, p.s);
    const tone = (st(cur).attrs[ss[k]]||{}).tone;
    const cls = tone ? "tone-"+tone : (k%2 ? "alt" : "");
    // слова с оффсетами для dblclick
    let inner = "";
    const re = /\\S+/g; let m;
    const seg = T.slice(p.s, p.e);
    let last = 0;
    while((m = re.exec(seg))){
      inner += esc(seg.slice(last, m.index));
      inner += `<span class="w" data-o="${p.s+m.index}">${esc(m[0])}</span>`;
      last = m.index + m[0].length;
    }
    inner += esc(seg.slice(last));
    html += `<span class="u ${cls}" data-seg="${k}">${inner}</span>`;
  });
  if(open) html += "</p>";
  document.getElementById("text").innerHTML = html;
}

function renderSegs(){
  hovK = null;
  const r = byId[cur], T = r.text, ss = segStarts(cur), attrs = st(cur).attrs;
  const ends = [...ss.slice(1), T.length];
  let html = "";
  ss.forEach((s,k)=>{
    const a = attrs[s] || {};
    const preview = T.slice(s, ends[k]).trim().replace(/\\s+/g," ");
    const tbtns = TONES.map(t=>
      `<button class="tbtn${a.tone===t?" sel-"+t:""}" data-seg="${k}" data-tone="${t}">${TONE_RU[t]}</button>`
    ).join("");
    html += `<div class="seg-item" data-seg="${k}">
      <div class="num"><span>сегмент ${k+1} · ${ends[k]-s} симв.${a.tone?"":" · <span class=warn>тон не задан</span>"}</span>
        ${k>0?`<button class="xbtn" data-x="${s}" title="убрать границу перед сегментом — склеить с предыдущим">✕ склеить с предыдущим</button>`:""}</div>
      <div class="prev"><span class="short">${esc(preview.slice(0,110))}${preview.length>110?"…":""}</span><span class="full">${esc(preview)}</span></div>
      <div class="tones">${tbtns}</div>
      <input type="text" placeholder="объект оценки (например: общежитие)"
        data-seg="${k}" value="${esc(a.obj||"").replace(/"/g,"&quot;")}">
    </div>`;
  });
  document.getElementById("segs").innerHTML = html;
}

function renderProgress(){
  const done = order.filter(rid=>S[rid] && S[rid].done).length;
  document.getElementById("progress").textContent = `готово ${done} из ${order.length}`;
}

// -------- события
document.getElementById("text").addEventListener("click", ev=>{
  const g = ev.target.closest(".gap,.pargap");
  if(g) toggleBound(cur, +g.dataset.o);
});
document.getElementById("text").addEventListener("dblclick", ev=>{
  const w = ev.target.closest(".w");
  if(!w) return;
  ev.preventDefault();
  const o = +w.dataset.o;
  if(o>0 && o<byId[cur].len) toggleBound(cur, o);
});
// -------- наведение: сегмент слева ↔ карточка справа
let hovK = null;
function hover(k, from){
  if(k === hovK) return;
  document.querySelectorAll(".u.hov").forEach(u=>u.classList.remove("hov"));
  document.querySelectorAll(".seg-item.hl").forEach(c=>c.classList.remove("hl"));
  hovK = k;
  if(k === null) return;
  const us = document.querySelectorAll(`.u[data-seg="${k}"]`);
  us.forEach(u=>u.classList.add("hov"));
  const card = document.querySelector(`.seg-item[data-seg="${k}"]`);
  if(card) card.classList.add("hl");
  // прокручиваем только противоположную панель, ту, где мышь, не трогаем
  if(from === "text" && card) card.scrollIntoView({block:"nearest"});
  if(from === "segs" && us[0]) us[0].scrollIntoView({block:"nearest"});
}
document.getElementById("text").addEventListener("mouseover", ev=>{
  const u = ev.target.closest(".u");
  if(u) hover(+u.dataset.seg, "text");
});
document.getElementById("segs").addEventListener("mouseover", ev=>{
  const c = ev.target.closest(".seg-item");
  if(c) hover(+c.dataset.seg, "segs");
});
document.getElementById("text").addEventListener("mouseleave", ()=>hover(null));
document.getElementById("segs").addEventListener("mouseleave", ()=>hover(null));

document.getElementById("segs").addEventListener("click", ev=>{
  const x = ev.target.closest(".xbtn");
  if(x){ toggleBound(cur, +x.dataset.x); return; }
  const b = ev.target.closest(".tbtn");
  if(b){
    const ss = segStarts(cur), s = ss[+b.dataset.seg];
    const a = st(cur).attrs[s] || (st(cur).attrs[s]={});
    snap(cur);
    a.tone = a.tone===b.dataset.tone ? null : b.dataset.tone;
    save(); renderText(); renderSegs();
    return;
  }
  const item = ev.target.closest(".seg-item");
  if(item && !ev.target.closest("input")){
    document.querySelectorAll(".u.hlseg").forEach(u=>u.classList.remove("hlseg"));
    const us = document.querySelectorAll(`.u[data-seg="${item.dataset.seg}"]`);
    us.forEach(u=>u.classList.add("hlseg"));
    if(us[0]){
      const box = document.getElementById("text");
      box.scrollTop = us[0].offsetTop - box.offsetTop - 30;
    }
  }
});
// снимок один раз на правку поля объекта, а не на каждую букву
document.getElementById("segs").addEventListener("focusin", ev=>{
  if(ev.target.closest("input[type=text]")) snap(cur);
});
document.getElementById("segs").addEventListener("input", ev=>{
  const inp = ev.target.closest("input[type=text]");
  if(!inp) return;
  const ss = segStarts(cur), s = ss[+inp.dataset.seg];
  const a = st(cur).attrs[s] || (st(cur).attrs[s]={});
  a.obj = inp.value;
  save();
});
document.getElementById("done").addEventListener("change", ev=>{
  snap(cur); st(cur).done = ev.target.checked; save(); fillPick();
});
pick.addEventListener("change", ()=>{ cur = pick.value; render(); });
document.getElementById("prev").onclick = ()=>{ const i = order.indexOf(cur); cur = order[(i-1+order.length)%order.length]; render(); };
document.getElementById("next").onclick = ()=>{ const i = order.indexOf(cur); cur = order[(i+1)%order.length]; render(); };

// -------- экспорт / бэкап
function download(name, content, type){
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([content], {type}));
  a.download = name; a.click();
  URL.revokeObjectURL(a.href);
}
document.getElementById("export").onclick = ()=>{
  let noTone = 0, rows = [["review_id","sentiment_doc","seg_num","object","tone","seg_len","seg_text"]];
  for(const rid of order){
    const r = byId[rid], ss = segStarts(rid), ends = [...ss.slice(1), r.len];
    let n = 0;
    ss.forEach((s,k)=>{
      const t = r.text.slice(s, ends[k]).trim();
      if(!t) return;
      const a = (S[rid] && S[rid].attrs[s]) || {};
      if(!a.tone) noTone++;
      rows.push([rid, r.label, ++n, a.obj||"", TONE_NUM[a.tone]||"", t.length, t]);
    });
  }
  const csv = "\\ufeff" + rows.map(r=>r.map(x=>{
    x = String(x);
    return /[",\\n]/.test(x) ? '"'+x.replace(/"/g,'""')+'"' : x;
  }).join(",")).join("\\r\\n");
  download("segments_v7_human.csv", csv, "text/csv;charset=utf-8");
  const done = order.filter(rid=>S[rid] && S[rid].done).length;
  alert(`Экспортировано. Готовых отзывов: ${done}/${order.length}. Сегментов без тона: ${noTone}.`);
};
document.getElementById("backup").onclick = ()=>
  download("annotator_backup.json", JSON.stringify(S), "application/json");
document.getElementById("restore").onclick = ()=>document.getElementById("restoreFile").click();
document.getElementById("restoreFile").addEventListener("change", ev=>{
  const f = ev.target.files[0];
  if(!f) return;
  const rd = new FileReader();
  rd.onload = ()=>{
    try{
      S = JSON.parse(rd.result);
      save(); render();
      alert("Загружено.");
    }catch(e){ alert("Не удалось прочитать JSON: "+e); }
  };
  rd.readAsText(f);
});

render();
document.getElementById("undo").onclick = undo;
document.getElementById("loadpre").onclick = ()=>{
  if(!PRE[cur]) return;
  if(!confirm("Заменить разметку этого отзыва предразметкой LLM? Вернуть можно кнопкой «Отменить».")) return;
  snap(cur);
  S[cur] = JSON.parse(JSON.stringify(PRE[cur]));
  save(); render();
};
document.addEventListener("keydown", ev=>{
  if((ev.ctrlKey||ev.metaKey) && !ev.shiftKey && ev.code==="KeyZ" && !(ev.target.matches && ev.target.matches("input,textarea"))){
    ev.preventDefault(); undo();
  }
});
</script>
"""

html = html.replace("__PAYLOAD__", payload).replace("__PRE__", pre_payload)
with open("annotator.html", "w", encoding="utf-8") as f:
    f.write(html)
print(f"annotator.html written, payload {len(payload)} bytes, reviews {len(data)}, "
      f"units {sum(len(d['units']) for d in data)}")

"""Аудиоплеер звонка с метками замечаний на волне (wavesurfer.js v7 + Regions). Вырос из scripts/spike_wavesurfer.py.

- `build_player_html(...)` — чистая функция, возвращает самодостаточный HTML
  (wavesurfer встраивается инлайном из vendor/wavesurfer/, фолбэк на CDN;
  аудио — base64 data URI). Streamlit внутри функции не импортируется.
- `streamlit run scripts/spike_wavesurfer.py` — демо на scripts/spike_assets/demo_call.*

Всё взаимодействие (seek, подсветка реплик, тултипы, фильтр снятых) — на JS внутри
iframe, без перезапусков Streamlit. Внешнее управление — только через `seek_to`
(меняет HTML => Streamlit пересоздаёт iframe).
"""
from __future__ import annotations

import base64
import json
from functools import lru_cache
from pathlib import Path

WAVESURFER_VERSION = "7.12.12"
_ROOT = Path(__file__).resolve().parents[1]
_VENDOR = _ROOT / "vendor" / "wavesurfer"
_CDN = f"https://cdn.jsdelivr.net/npm/wavesurfer.js@{WAVESURFER_VERSION}/dist"
_BUNDLES = (("wavesurfer.min.js", "wavesurfer.min.js"), ("regions.min.js", "plugins/regions.min.js"))


@lru_cache(maxsize=1)
def _vendor_scripts() -> str:
    """<script>-теги: инлайн из vendor/, либо CDN, если локального файла нет."""
    tags = []
    for local, cdn_path in _BUNDLES:
        p = _VENDOR / local
        if p.is_file():
            js = p.read_text(encoding="utf-8").replace("</script", "<\\/script")
            tags.append(f"<script data-src=\"vendor/{local}\">{js}</script>")
        else:
            tags.append(f"<script src=\"{_CDN}/{cdn_path}\" crossorigin=\"anonymous\"></script>")
    return "\n".join(tags)


def _json_for_script(obj) -> str:
    return (json.dumps(obj, ensure_ascii=False)
            .replace("</", "<\\/").replace("<!--", "<\\!--")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def build_player_html(audio_bytes: bytes, mime: str, turns: list[dict], findings: list[dict],
                      height: int = 520, seek_to: float | None = None, nonce: int = 0, untimed: int = 0,
                      notes: list[dict] | None = None, call_id: str = "") -> str:
    """Самодостаточный HTML плеера. `height` — высота iframe (передайте то же значение
    в components.html). `seek_to` — секунда, куда перемотать после загрузки (и попытаться
    запустить воспроизведение; если браузер блокирует autoplay — останется на паузе)."""
    data = {
        "audio": f"data:{mime or 'audio/mpeg'};base64," + base64.b64encode(audio_bytes).decode("ascii"),
        "turns": turns or [],
        "findings": findings or [],
        "seek_to": None if seek_to is None else max(0.0, float(seek_to)),
        "untimed": int(untimed),
        "notes": [{"id": n["id"], "t": n["t"], "text": n["text"]} for n in (notes or [])],  # заметки руководителя — синие пины
        "call_id": call_id,  # замечания без момента на записи («нет резюме») — относятся ко всему звонку
        "nonce": nonce,  # меняется при каждом внешнем переходе -> iframe пересоздаётся даже при том же seek_to
    }
    return (_TEMPLATE
            .replace("__HEIGHT__", str(int(height)))
            .replace("__VENDOR__", _vendor_scripts())
            .replace("__DATA__", _json_for_script(data)))


_TEMPLATE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script>
(function(){
  function report(msg){
    document.documentElement.setAttribute('data-ws-state','error');
    var box=document.getElementById('ws-errors');
    if(!box){ (window.__wsEarlyErrors=window.__wsEarlyErrors||[]).push(msg); return; }
    var d=document.createElement('div'); d.textContent=msg; box.appendChild(d); box.hidden=false;
  }
  window.__wsReport=report;
  window.addEventListener('error',function(e){ report('JS: '+(e.message||e)+(e.lineno?' @'+e.lineno+':'+e.colno:'')); });
  window.addEventListener('unhandledrejection',function(e){ var r=e.reason; report('Promise: '+(r&&(r.message||r))); });
})();
</script>
__VENDOR__
<style>
  @font-face{font-family:Inter;src:url('/app/static/fonts/inter-cyrillic.woff2') format('woff2');font-weight:100 900;unicode-range:U+0301,U+0400-045F,U+0490-0491,U+04B0-04B1,U+2116}
  @font-face{font-family:Inter;src:url('/app/static/fonts/inter-latin.woff2') format('woff2');font-weight:100 900}
  :root{
    --bg:#ffffff; --panel:#f2f2f2; --line:#e3e3e3; --text:#222222; --muted:#7b7d85;
    --accent:#6fb316; --accent-h:#5aa000; --crit:#e5484d; --crit-bg:#fdeeee; --minor:#e8a317; --minor-bg:#fff6dc;
    --rej:#9aa3ae; --answer:#196dff; --note:#1e3a8a; --active:#eef6e3;
  }
  *{box-sizing:border-box}
  html,body{margin:0;padding:0;background:var(--bg);color:var(--text);
    font:14px/1.45 Inter,system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;overflow:hidden}
  .app{height:__HEIGHT__px;display:flex;flex-direction:column;gap:10px;padding:12px 14px;
    border:1px solid var(--line);border-radius:0}
  .bar{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
  .play{width:38px;height:38px;border-radius:50%;border:0;background:var(--accent);color:#fff;
    display:grid;place-items:center;cursor:pointer;flex:none;box-shadow:0 1px 3px rgba(111,179,22,.4)}
  .play:hover{background:var(--accent-h)}
  .play:hover{filter:brightness(1.08)} .play svg{width:16px;height:16px;fill:currentColor}
  .time{font-variant-numeric:tabular-nums;font-weight:600;min-width:104px}
  .time .dur{color:var(--muted);font-weight:500}
  select{font:inherit;font-size:13px;padding:3px 6px;border:1px solid var(--line);border-radius:0;background:#fff}
  .spacer{flex:1}
  .legend{display:flex;gap:12px;color:var(--muted);font-size:12.5px;align-items:center}
  .legend i{display:inline-block;width:10px;height:10px;border-radius:0;margin-right:5px;vertical-align:-1px}
  .toggle{font-size:12.5px;color:var(--muted);display:flex;align-items:center;gap:5px;cursor:pointer;user-select:none}
  .hint{font-size:12px;color:var(--muted)}
  .wavebox{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:0;padding:6px 10px 2px}
  .lane{position:relative;height:0;transition:height .15s}
  .link{position:absolute;height:18px;cursor:pointer}
  .link .ln{position:absolute;left:0;right:0;top:9px;border-top:2px dashed var(--c)}
  .link .cap{position:absolute;top:9px;width:2px;height:var(--drop,8px);opacity:.85}
  .link .cap.l{left:-1px;background:var(--q)} .link .cap.r{right:-1px;background:var(--c)}
  .link .badge{position:absolute;left:50%;top:0;transform:translateX(-50%);background:var(--c);color:#fff;
    font-size:11px;font-weight:700;line-height:18px;padding:0 8px;border-radius:0;white-space:nowrap;
    box-shadow:0 1px 2px rgba(0,0,0,.15)}
  .link:hover .badge{filter:brightness(1.1)}
  #wave{position:relative;cursor:pointer}
  .hovert{position:absolute;top:2px;transform:translateX(-50%);font-size:11px;background:#34374a;color:#fff;
    padding:1px 5px;border-radius:0;pointer-events:none;display:none;z-index:5;font-variant-numeric:tabular-nums}
  .ruler{position:relative;height:16px;font-size:10.5px;color:var(--muted);font-variant-numeric:tabular-nums}
  .ruler span{position:absolute;top:2px;transform:translateX(-50%)}
  .ruler span::before{content:'';position:absolute;left:50%;top:-3px;width:1px;height:3px;background:#c3cad5}
  .pins{position:relative;height:22px;margin:2px 0 0}
  .pin{position:absolute;top:2px;width:17px;height:17px;margin-left:-8px;border-radius:50%;background:var(--pc);color:#fff;
    font:700 10px/17px Inter,system-ui,sans-serif;text-align:center;cursor:pointer;box-shadow:0 1px 2px rgba(0,0,0,.25);
    transition:transform .1s}
  .pin.note{border-radius:0;width:15px;height:15px;margin-left:-7px;top:3px}
  .pin:hover,.pin.active{transform:scale(1.2);box-shadow:0 0 0 2px #fff,0 0 0 3px var(--pc)}
  .pin.rej{opacity:.45}
  .noterow{display:flex;gap:6px;align-items:center}
  .noterow input{font:inherit;font-size:13px;padding:5px 8px;border:1px solid var(--line);border-radius:0;background:#fff;color:var(--text)}
  .noterow #noteT{width:58px;font-variant-numeric:tabular-nums;text-align:center}
  .noterow #noteText{flex:1;min-width:0}
  .noterow button{font:inherit;font-size:13px;font-weight:600;padding:5px 12px;border:0;border-radius:0;background:var(--note);color:#fff;cursor:pointer}
  .noterow button:hover{filter:brightness(1.15)}
  .noterow .saved{font-size:12px;color:var(--muted)}
  .chips{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
  .chips .lbl{font-size:12px;color:var(--muted);margin-right:2px}
  .chip{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);background:#fff;border-radius:0;
    padding:3px 10px 3px 4px;font:inherit;font-size:13px;cursor:pointer;color:var(--text);transition:box-shadow .15s,background .15s}
  .chip:hover{box-shadow:0 1px 4px rgba(0,0,0,.12)}
  .chip .n{width:20px;height:20px;border-radius:50%;display:grid;place-items:center;color:#fff;font-size:11px;font-weight:700;background:var(--sc)}
  .chip .t{font-variant-numeric:tabular-nums;color:var(--muted);font-size:12px}
  .chip .st{font-size:12px;color:var(--muted)}
  .chip .to{font-size:12px;color:var(--answer);font-weight:600;border-left:1px solid var(--line);padding-left:6px}
  .chip .to:hover{text-decoration:underline}
  .chip.playing{background:var(--active);border-color:#bcdc92}
  .chip.sel{box-shadow:0 0 0 2px var(--sc)}
  .chip.rej{opacity:.6} .chip.rej .ttl{text-decoration:line-through}
  .transcript{position:relative;flex:1;min-height:110px;overflow-y:auto;overflow-x:hidden;border:1px solid var(--line);border-radius:0;padding:8px 4px 4px}
  .turn .cp{border:0;background:none;cursor:pointer;color:var(--muted);font-size:13px;padding:0 4px;opacity:0;transition:opacity .1s}
  .turn:hover .cp{opacity:1} .turn .cp:hover{color:#111} .turn .cp.ok{opacity:1;color:var(--accent-h)}
  .turn{display:grid;grid-template-columns:50px 74px 1fr auto auto;gap:8px;align-items:baseline;padding:5px 8px;
    border-radius:0;border-left:3px solid transparent;cursor:pointer}
  .turn:hover{background:#f7f7f7}
  .turn .tc{font-variant-numeric:tabular-nums;font-size:12px;color:var(--muted)}
  .turn .who{font-size:12px;font-weight:600;color:#495256}
  .turn.client .who{color:#4a8a00}
  .turn .refs{display:flex;gap:3px}
  .turn .refs b{width:17px;height:17px;border-radius:50%;display:grid;place-items:center;color:#fff;font-size:10px;background:var(--sc)}
  .turn.ref-minor{border-left-color:var(--minor);background:var(--minor-bg)}
  .turn.ref-critical{border-left-color:var(--crit);background:var(--crit-bg)}
  .turn.ref-rejected{border-left-color:var(--rej)}
  .turn.active{background:var(--active);box-shadow:inset 0 0 0 1px #bcdc92}
  .turn.active .tc{color:var(--accent);font-weight:600}
  .tip{position:fixed;z-index:50;max-width:340px;background:#34374a;color:#fff;border-radius:0;padding:8px 10px;
    font-size:12.5px;line-height:1.4;box-shadow:0 6px 20px rgba(0,0,0,.25);pointer-events:none;display:none}
  .tip .h{font-weight:700;font-size:13px;margin-bottom:2px}
  .tip .m{color:#cbd5e1;font-size:11.5px;margin-bottom:4px}
  .tip .a{color:#9fc4ff;margin-top:4px}
  #ws-errors{background:#fef2f2;color:#991b1b;border:1px solid #fecaca;border-radius:0;padding:6px 10px;font-size:12px}
  #ws-loading{position:absolute;inset:0;display:grid;place-items:center;color:var(--muted);font-size:13px}
</style></head>
<body>
<div class="app">
  <div class="bar">
    <button class="play" id="play" title="Воспроизвести / пауза (пробел)" aria-label="Воспроизвести"></button>
    <div class="time"><span id="cur">00:00</span> <span class="dur">/ <span id="dur">--:--</span></span></div>
    <select id="rate" title="Скорость"><option value="1">1×</option><option value="1.25">1.25×</option>
      <option value="1.5">1.5×</option><option value="2">2×</option></select>
    <span class="hint" id="hint"></span>
    <div class="spacer"></div>
    <div class="legend"><span><i style="background:var(--crit)"></i>критичное</span>
      <span><i style="background:var(--minor)"></i>некритичное</span>
      <span><i style="background:var(--answer)"></i>ответ оператора</span>
      <span><i style="background:var(--note)"></i>заметка руководителя</span></div>
    <label class="toggle"><input type="checkbox" id="showRej"> показывать снятые</label>
  </div>
  <div class="wavebox">
    <div class="lane" id="lane"></div>
    <div id="wave"><div id="ws-loading">Загрузка аудио…</div></div>
    <div class="hovert" id="hovert"></div>
    <div class="pins" id="pins"></div>
    <div class="ruler" id="ruler"></div>
  </div>
  <div class="noterow">
    <input id="noteT" value="00:00" title="Момент записи: подставляется при клике по волне или паузе" aria-label="Таймкод">
    <input id="noteText" placeholder="Заметка на этом моменте: работа над ошибками для специалиста" aria-label="Заметка руководителя">
    <button id="noteAdd" type="button">Добавить</button>
    <span class="saved" id="noteSaved"></span>
  </div>
  <div class="chips" id="chips"></div>
  <div class="transcript" id="tr"></div>
  <div id="ws-errors" hidden></div>
</div>
<div class="tip" id="tip"></div>
<pre id="selftest" hidden></pre>
<script type="application/json" id="player-data">__DATA__</script>
<script>
(function(){
  var report = window.__wsReport;
  (window.__wsEarlyErrors||[]).forEach(report);
  var root = document.documentElement;
  root.setAttribute('data-ws-state','loading');

  var DATA = JSON.parse(document.getElementById('player-data').textContent);
  var turns = (DATA.turns||[]).slice().sort(function(a,b){return a.start-b.start;});
  var findings = DATA.findings||[];
  var notes = (DATA.notes||[]).slice();
  var NOTE = '#1e3a8a';
  findings.forEach(function(f,i){ f._n=i+1; });

  var SEV = {
    critical:{line:'#e5484d', fill:'rgba(229,72,77,0.22)', label:'Критичное', cls:'critical'},
    minor:{line:'#e8a317', fill:'rgba(245,170,30,0.26)', label:'Некритичное', cls:'minor'},
    rejected:{line:'#9aa3ae', fill:'rgba(154,163,174,0.16)', label:'Снято', cls:'rejected'}
  };
  var ANSWER = '#196dff';
  var STATUS = {pending:'ожидает проверки', confirmed:'подтверждено', edited:'исправлено', rejected:'снято'};
  var STATUS_ICON = {pending:'•', confirmed:'✓', edited:'✎', rejected:'✕'};
  var ICON_PLAY = '<svg viewBox="0 0 16 16"><path d="M4 2.5v11l9-5.5z"/></svg>';
  var ICON_PAUSE = '<svg viewBox="0 0 16 16"><path d="M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z"/></svg>';

  function $(id){ return document.getElementById(id); }
  function el(tag, cls, text){ var e=document.createElement(tag); if(cls) e.className=cls; if(text!=null) e.textContent=text; return e; }
  function fmt(s){ s=Math.max(0,Math.floor(s||0)); return String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0'); }
  function sevOf(f){ return f.status==='rejected' ? SEV.rejected : (SEV[f.severity]||SEV.minor); }
  function lagOf(f){ return f.lag_sec!=null ? f.lag_sec : (f.linked_t - f.t_end); }
  var showRejected = false;
  function visible(){ return findings.filter(function(f){ return showRejected || f.status!=='rejected'; })
                                     .sort(function(a,b){ return a.t_start-b.t_start; }); }

  if(!window.WaveSurfer || !window.WaveSurfer.Regions){ report('wavesurfer.js не загрузился (нет локального бандла и CDN недоступен)'); return; }

  // --- аудио: data URI -> Blob URL (быстрее и без лимитов длины src) ---
  var audioUrl = DATA.audio;
  try {
    var comma = audioUrl.indexOf(','), head = audioUrl.slice(5, comma), bin = atob(audioUrl.slice(comma+1));
    var u8 = new Uint8Array(bin.length); for (var i=0;i<bin.length;i++) u8[i]=bin.charCodeAt(i);
    audioUrl = URL.createObjectURL(new Blob([u8], {type: head.split(';')[0]}));
  } catch(e) { /* оставляем data URI */ }

  var regions = WaveSurfer.Regions.create();
  var ws = WaveSurfer.create({
    container:'#wave', height:96, url:audioUrl, plugins:[regions],
    waveColor:'#cfd3d6', progressColor:'#6fb316', cursorColor:'#222222', cursorWidth:2,
    barWidth:2, barGap:1, barRadius:2, normalize:true, dragToSeek:true
  });
  window.__ws = ws; window.__regions = regions;
  var duration = 0;

  var playBtn = $('play'); playBtn.innerHTML = ICON_PLAY;
  function setHint(t){ $('hint').textContent = t||''; }
  function tryPlay(){
    var p = ws.play();
    if (p && p.catch) p.catch(function(){ setHint('Браузер заблокировал автозапуск — нажмите ▶'); });
  }
  function jump(t){ var target=Math.max(0,(t||0)-2); ws.setTime(target); onTime(target); tryPlay(); }
  playBtn.onclick = function(){ setHint(''); var p=ws.playPause(); if(p&&p.catch) p.catch(function(){}); };
  ws.on('play', function(){ playBtn.innerHTML=ICON_PAUSE; setHint(''); });
  ws.on('pause', function(){ playBtn.innerHTML=ICON_PLAY; });
  ws.on('finish', function(){ playBtn.innerHTML=ICON_PLAY; });
  $('rate').onchange = function(){ ws.setPlaybackRate(parseFloat(this.value), true); };
  document.addEventListener('keydown', function(e){
    if (e.code==='Space' && !/INPUT|SELECT|TEXTAREA|BUTTON/.test(e.target.tagName)) { e.preventDefault(); ws.playPause(); }
  });
  ws.on('error', function(e){ report('Аудио: '+(e&&(e.message||e))); });

  // --- тултип ---
  var tip = $('tip');
  function showTip(f, kind, ev){
    tip.replaceChildren();
    var s = sevOf(f);
    tip.appendChild(el('div','h', f._n+'. '+(f.title||f.criterion||'Замечание')));
    tip.appendChild(el('div','m', s.label+' · '+(STATUS[f.status]||f.status||'')+' · '+fmt(f.t_start)+'–'+fmt(f.t_end)));
    if (f.why) tip.appendChild(el('div','w', f.why));
    if (f.linked_t!=null) tip.appendChild(el('div','a', (kind==='q'?'Ответ оператора: ':'Это ответ оператора: ')+fmt(f.linked_t)+', через '+Math.round(lagOf(f))+' с'));
    tip.style.display='block'; moveTip(ev);
  }
  function moveTip(ev){
    var w=tip.offsetWidth, h=tip.offsetHeight, x=ev.clientX+14, y=ev.clientY+16;
    if (x+w > window.innerWidth-6) x = Math.max(6, ev.clientX-w-14);
    if (y+h > window.innerHeight-6) y = Math.max(6, ev.clientY-h-12);
    tip.style.left=x+'px'; tip.style.top=y+'px';
  }
  function hideTip(){ tip.style.display='none'; }
  function hoverable(node, f, kind){
    node.addEventListener('mouseenter', function(e){ showTip(f, kind, e); });
    node.addEventListener('mousemove', moveTip);
    node.addEventListener('mouseleave', hideTip);
  }

  // --- пины замечаний вдоль нижней кромки волны; интервал подсвечивается только у наведённого / выбранного ---
  function answerTag(color){
    var b=document.createElement('div'); b.textContent='ответ';
    b.style.cssText='display:inline-block;background:'+color+';color:#fff;font:600 10px/14px Inter,system-ui,-apple-system,sans-serif;padding:0 5px;border-radius:0;margin-top:3px;white-space:nowrap';
    return b;
  }
  var activeId=null, hoverId=null, hlFinding=null;
  function byId(id){ return findings.find(function(f){ return f.id===id; }) || null; }
  function highlight(){
    var f = byId(hoverId) || byId(activeId);
    regions.clearRegions(); hlFinding=f;
    if (f) {
      var s=sevOf(f), end=Math.max(f.t_end||f.t_start, f.t_start+0.4);
      var r=regions.addRegion({id:'hl', start:f.t_start, end:end, color:s.fill, drag:false, resize:false});
      r.element.style.borderLeft='2px solid '+s.line; r.element.style.borderRadius='3px'; r.element.style.pointerEvents='none';
      if (f.linked_t!=null) {
        var m=regions.addRegion({id:'hl-a', start:f.linked_t, color:ANSWER, drag:false, resize:false, content:answerTag(ANSWER)});
        m.element.style.cursor='pointer'; if (m.content) m.content.style.padding='0';
      }
    }
    document.querySelectorAll('.pin[data-fid]').forEach(function(p){ p.classList.toggle('active', !!f && p.dataset.fid===f.id); });
    document.querySelectorAll('.chip').forEach(function(c){ c.classList.toggle('sel', !!f && c.dataset.fid===f.id); });
    root.setAttribute('data-regions', String(regions.getRegions().length));
  }
  function select(f){ activeId=f.id; highlight(); jump(f.t_start); }
  function noteTip(n, ev){
    tip.replaceChildren();
    tip.appendChild(el('div','h', 'Заметка руководителя · '+fmt(n.t)));
    tip.appendChild(el('div','w', n.text));
    tip.style.display='block'; moveTip(ev);
  }
  function renderPins(){
    var box=$('pins'); box.replaceChildren(); if(!duration) return;
    var W=box.clientWidth||1, MIN=18, last=-99;
    var items = visible().map(function(f){ return {x:f.t_start/duration*W, f:f}; })
      .concat(notes.map(function(n){ return {x:n.t/duration*W, n:n}; }))
      .sort(function(a,b){ return a.x-b.x; });
    items.forEach(function(it){
      var x=Math.max(9, Math.min(W-9, it.x)); if (x-last<MIN) x=last+MIN; last=x;  // разносим пины одной секунды
      var p;
      if (it.f) {
        var f=it.f, s=sevOf(f);
        p=el('div','pin'+(f.status==='rejected'?' rej':''), String(f._n)); p.dataset.fid=f.id;
        p.style.setProperty('--pc', s.line);
        p.addEventListener('mouseenter', function(e){ hoverId=f.id; highlight(); showTip(f,'q',e); });
        p.addEventListener('mousemove', moveTip);
        p.addEventListener('mouseleave', function(){ hoverId=null; highlight(); hideTip(); });
        p.onclick=function(){ select(f); };
      } else {
        var n=it.n;
        p=el('div','pin note'); p.dataset.nid=n.id; p.style.setProperty('--pc', NOTE);
        p.addEventListener('mouseenter', function(e){ noteTip(n,e); });
        p.addEventListener('mousemove', moveTip);
        p.addEventListener('mouseleave', hideTip);
        p.onclick=function(){ jump(n.t); };
      }
      p.style.left=x+'px'; box.appendChild(p);
    });
    root.setAttribute('data-pins', String(items.length));
  }
  regions.on('region-clicked', function(r, e){
    if (e) e.stopPropagation();
    if (r.id==='hl-a' && hlFinding) jump(hlFinding.linked_t);
  });

  // --- заметка руководителя на таймкоде: уходит в приложение через скрытое поле страницы (окно того же источника) ---
  function parseT(v){ var m=String(v||'').trim().match(/^(\d{1,3}):(\d{1,2})$/); if(!m) return null; return (+m[1])*60+(+m[2]); }
  function setNoteT(t){ $('noteT').value=fmt(t); }
  function sendToApp(obj){
    try {
      var P=window.parent, inp=P.document.querySelector('.st-key-note_bridge input');
      if (!inp) return false;
      var setter=Object.getOwnPropertyDescriptor(P.HTMLInputElement.prototype,'value').set;
      setter.call(inp, JSON.stringify(obj));
      inp.dispatchEvent(new P.Event('input', {bubbles:true}));
      inp.dispatchEvent(new P.KeyboardEvent('keydown', {key:'Enter', code:'Enter', keyCode:13, which:13, bubbles:true}));
      return true;
    } catch(e) { report('Заметка не отправлена: '+e); return false; }
  }
  function addNote(){
    var text=$('noteText').value.trim(), t=parseT($('noteT').value);
    if (!text) { $('noteText').focus(); return; }
    if (t==null) { $('noteT').focus(); $('noteSaved').textContent='таймкод в виде ММ:СС'; return; }
    t=Math.min(t, duration||t);
    notes.push({id:'new', t:t, text:text}); renderPins();
    var ok=sendToApp({call:DATA.call_id, t:t, text:text, nonce:Date.now()});
    $('noteText').value=''; $('noteSaved').textContent = ok ? 'сохранено' : 'не сохранилось — обновите страницу';
  }
  $('noteAdd').onclick=addNote;
  $('noteText').addEventListener('keydown', function(e){ if (e.key==='Enter') { e.preventDefault(); addNote(); } });
  $('noteText').addEventListener('focus', function(){ if (ws.isPlaying()) setNoteT(ws.getCurrentTime()); });
  ws.on('interaction', function(t){ setNoteT(t); });
  ws.on('pause', function(){ setNoteT(ws.getCurrentTime()); });

  // --- полоса связи «вопрос → ответ» над волной ---
  function pct(t){ return (duration ? Math.max(0,Math.min(100, t/duration*100)) : 0)+'%'; }
  function renderLane(){
    var lane=$('lane'); lane.replaceChildren();
    var links = visible().filter(function(f){ return f.linked_t!=null; });
    var rows=[], placed=[], ROW=22;
    links.forEach(function(f){
      var a=Math.min(f.t_end, f.linked_t), b=Math.max(f.t_end, f.linked_t);
      var row = rows.findIndex(function(endT){ return endT < a - duration*0.06; });
      if (row<0) { row=rows.length; rows.push(b); } else rows[row]=b;
      placed.push({f:f,a:a,b:b,row:row});
    });
    var laneH = rows.length ? rows.length*ROW+6 : 0;
    lane.style.height = laneH+'px';
    placed.forEach(function(p){
      var f=p.f, rej=f.status==='rejected', s=sevOf(f), top=p.row*ROW+2;
      var d=el('div','link'); d.style.left=pct(p.a); d.style.width='calc('+pct(p.b)+' - '+pct(p.a)+')'; d.style.top=top+'px';
      d.style.setProperty('--c', rej ? s.line : ANSWER); d.style.setProperty('--q', s.line);
      d.style.setProperty('--drop', (laneH-top-9+6)+'px');
      d.appendChild(el('div','ln')); d.appendChild(el('div','cap l')); d.appendChild(el('div','cap r'));
      d.appendChild(el('span','badge', '+'+Math.round(lagOf(f))+' с'));
      hoverable(d, f, 'q');
      d.onclick = function(){ jump(f.linked_t); };
      lane.appendChild(d);
    });
  }

  function renderRuler(){
    var ruler=$('ruler'); ruler.replaceChildren(); if(!duration) return;
    var steps=[5,10,15,30,60,120,300], step=steps[steps.length-1];
    for (var i=0;i<steps.length;i++){ if (duration/steps[i] <= 8) { step=steps[i]; break; } }  // ≤ 8 подписей: иначе «00:00» и «00:15» слипаются на узкой колонке
    for (var t=0; t<=duration+0.01; t+=step){
      var s=el('span',null,fmt(t)); s.style.left=pct(t);
      if (t===0) s.style.transform='none';
      ruler.appendChild(s);
    }
  }

  // --- чипы замечаний ---
  function renderChips(){
    var box=$('chips'); box.replaceChildren();
    var list=visible();
    box.appendChild(el('span','lbl', list.length ? 'Замечания:' :
      (DATA.untimed ? 'Меток на волне нет · замечание относится ко всему звонку' : 'Замечаний нет')));
    list.forEach(function(f){
      var s=sevOf(f), rej=f.status==='rejected';
      var c=el('button','chip'+(rej?' rej':'')); c.type='button'; c.dataset.fid=f.id;
      c.style.setProperty('--sc', s.line);
      c.appendChild(el('span','n', String(f._n)));
      c.appendChild(el('span','ttl', f.title||f.criterion));
      c.appendChild(el('span','t', fmt(f.t_start)));
      c.appendChild(el('span','st', STATUS_ICON[f.status]||''));
      c.title = (STATUS[f.status]||'') + (f.why ? ' — '+f.why : '');
      if (f.linked_t!=null) {
        var to=el('span','to', '→ '+fmt(f.linked_t)+' · +'+Math.round(lagOf(f))+' с');
        to.title='Перейти к ответу оператора';
        to.onclick=function(e){ e.stopPropagation(); jump(f.linked_t); };
        c.appendChild(to);
      }
      c.onclick=function(){ select(f); };
      c.onmouseenter=function(){ hoverId=f.id; highlight(); };
      c.onmouseleave=function(){ hoverId=null; highlight(); };
      box.appendChild(c);
    });
  }

  // копирование фразы: буфер обмена из встроенного окна бывает недоступен — тогда через скрытое поле
  function copyText(text, btn){
    function done(){ btn.textContent='✓'; btn.classList.add('ok'); setTimeout(function(){ btn.textContent='⧉'; btn.classList.remove('ok'); }, 1200); }
    function fallback(){
      var ta=document.createElement('textarea'); ta.value=text; ta.style.position='fixed'; ta.style.opacity='0';
      document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); done(); } catch(e) { window.prompt('Скопируйте фразу:', text); }
      document.body.removeChild(ta);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, fallback);
    else fallback();
  }

  // --- лента расшифровки ---
  var tr=$('tr'), rowsByIdx={}, rowList=[];
  turns.forEach(function(t){
    var r=el('div','turn '+(t.role==='client'?'client':'operator')); r.dataset.idx=t.idx;
    r.appendChild(el('span','tc', fmt(t.start)));
    r.appendChild(el('span','who', t.role==='client'?'Клиент':(t.role==='operator'?'Оператор':t.role)));
    r.appendChild(el('span','txt', t.text));
    var cp=el('button','cp','⧉'); cp.title='Скопировать фразу';
    cp.onclick=function(ev){
      ev.stopPropagation();
      var who=t.role==='client'?'Клиент':(t.role==='operator'?'Оператор':t.role);
      copyText(fmt(t.start)+' · '+who+': '+t.text, cp);
    };
    r.appendChild(cp);
    r.appendChild(el('span','refs'));
    r.onclick=function(){ jump(t.start); };
    tr.appendChild(r); rowsByIdx[t.idx]=r; rowList.push(r);
  });
  function renderTranscriptMarks(){
    rowList.forEach(function(r){ r.classList.remove('ref-critical','ref-minor','ref-rejected'); r.lastChild.replaceChildren(); });
    var rank={rejected:0, minor:1, critical:2};
    visible().forEach(function(f){
      var s=sevOf(f);
      (f.turns||[]).forEach(function(idx){
        var r=rowsByIdx[idx]; if(!r) return;
        var cur = ['critical','minor','rejected'].find(function(k){ return r.classList.contains('ref-'+k); });
        if (!cur || rank[s.cls] > rank[cur]) { if (cur) r.classList.remove('ref-'+cur); r.classList.add('ref-'+s.cls); }
        var b=el('b',null,String(f._n)); b.style.setProperty('--sc', s.line); b.title=f.title||'';
        r.lastChild.appendChild(b);
      });
    });
  }

  // --- синхронизация с воспроизведением ---
  var activeRow=null, lastUserScroll=0;
  ['wheel','touchmove'].forEach(function(ev){ tr.addEventListener(ev, function(){ lastUserScroll=Date.now(); }, {passive:true}); });
  function onTime(t){
    $('cur').textContent=fmt(t);
    var idx=-1;
    for (var i=0;i<turns.length;i++){ if (turns[i].start <= t+0.05) idx=i; else break; }
    var row = idx>=0 ? rowsByIdx[turns[idx].idx] : null;
    if (row !== activeRow) {
      if (activeRow) activeRow.classList.remove('active');
      activeRow=row;
      if (row) {
        row.classList.add('active');
        if (Date.now()-lastUserScroll > 2500) {
          var top=row.offsetTop - tr.clientHeight*0.35;
          tr.scrollTo({top:Math.max(0,top), behavior:'smooth'});
        }
      }
    }
    document.querySelectorAll('.chip').forEach(function(c){
      var f=findings.find(function(x){ return x.id===c.dataset.fid; });
      c.classList.toggle('playing', !!f && t>=f.t_start && t<=Math.max(f.t_end, f.t_start+0.4));
    });
  }
  ws.on('timeupdate', onTime);

  // время под курсором мыши
  var wave=$('wave'), hovert=$('hovert');
  wave.addEventListener('mousemove', function(e){
    if(!duration) return;
    var rc=wave.getBoundingClientRect(), x=e.clientX-rc.left;
    hovert.style.display='block'; hovert.style.left=(x+10)+'px'; hovert.textContent=fmt(x/rc.width*duration);
  });
  wave.addEventListener('mouseleave', function(){ hovert.style.display='none'; });

  function renderAll(){ renderPins(); highlight(); renderLane(); renderChips(); renderTranscriptMarks(); onTime(ws.getCurrentTime()); }
  $('showRej').onchange=function(){ showRejected=this.checked; renderAll(); };

  ws.on('decode', function(d){
    duration=d; var l=$('ws-loading'); if(l) l.remove();
    $('dur').textContent=fmt(d); renderRuler(); renderAll();
  });
  ws.on('ready', function(d){
    duration=d||duration;
    if (root.getAttribute('data-ws-state')!=='error') root.setAttribute('data-ws-state','ready');
    if (DATA.seek_to!=null) { ws.setTime(DATA.seek_to); onTime(DATA.seek_to); }  // без автозапуска: воспроизведение — только по действию руководителя
    if (location.hash==='#selftest') setTimeout(selfTest, 50);
  });
  window.addEventListener('resize', function(){ renderLane(); renderPins(); highlight(); });

  // --- самопроверка для headless-браузера: file://...html#selftest ---
  function selfTest(){
    var res={}, ok=true;
    function near(a,b){ return Math.abs(a-b)<0.35; }
    function check(name, fn, expected){
      try { fn(); var t=ws.getCurrentTime(); res[name]={time:+t.toFixed(2), expected:+expected.toFixed(2), ok:near(t,expected)}; ok=ok&&res[name].ok; }
      catch(e){ res[name]={error:String(e)}; ok=false; }
    }
    var f=visible()[0], linked=findings.find(function(x){return x.linked_t!=null && x.status!=='rejected';});
    check('pin_click', function(){ document.querySelector('.pin[data-fid="'+linked.id+'"]').click(); }, Math.max(0,linked.t_start-2));
    res.highlight_regions = regions.getRegions().length;  // интервал + метка ответа только у выбранного
    var ansEl=regions.getRegions().find(function(r){return r.id==='hl-a';}).element;
    check('answer_marker_click', function(){ ansEl.dispatchEvent(new MouseEvent('click',{bubbles:true})); }, Math.max(0,linked.linked_t-2));
    check('chip_click', function(){ document.querySelector('.chip[data-fid="'+f.id+'"]').click(); }, Math.max(0,f.t_start-2));
    check('link_badge_click', function(){ document.querySelector('.link').click(); }, Math.max(0,linked.linked_t-2));
    var t9=turns[turns.length-2];
    check('transcript_click', function(){ rowsByIdx[t9.idx].click(); }, Math.max(0,t9.start-2));
    res.active_row = activeRow ? +activeRow.dataset.idx : null;
    var before=document.querySelectorAll('.pin[data-fid]').length;
    $('showRej').click(); var after=document.querySelectorAll('.pin[data-fid]').length; $('showRej').click();
    res.pins_hidden_rejected=before; res.pins_with_rejected=after; res.lane_links=document.querySelectorAll('.link').length;
    res.canvas_count = (wave.querySelector('div') && wave.querySelector('div').shadowRoot) ? wave.querySelector('div').shadowRoot.querySelectorAll('canvas').length : -1;
    var tgt=Math.max(0,t9.start-2), exp=turns.filter(function(x){return x.start<=tgt+0.05;}).pop();
    res.expected_active_row = exp ? exp.idx : null;
    ok = ok && after>before && res.active_row===res.expected_active_row;
    var pre=$('selftest'); pre.hidden=false; pre.textContent=JSON.stringify(res);
    root.setAttribute('data-selftest', ok?'pass':'fail');
    ws.pause();
  }
})();
</script>
</body></html>
"""



def compact_audio(path: str | Path) -> bytes:
    """Перекодирует запись для встраивания в страницу: моно, 16 кГц, 32 кбит/с (кэш рядом с файлом)."""
    import subprocess

    path = Path(path)
    out = path.with_suffix(".player.mp3")
    if not out.exists() or out.stat().st_mtime < path.stat().st_mtime:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-ac", "1", "-ar", "16000",
                        "-b:a", "32k", str(out)], check=True)
    return out.read_bytes()


def player_findings(findings: list[dict]) -> list[dict]:
    """В плеер — только замечания с таймкодом (у «не выяснил потребности» места в записи нет)."""
    return [f for f in findings if f.get("t_start") is not None]

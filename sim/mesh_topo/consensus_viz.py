"""Interactive HTML replay of a consensus scenario run.

In the spirit of the DANCeRS web demo (robots tinted by their current
decision), rebuilt self-contained for OUR stack: the anonymous-beacon
simulator's vehicles on their road network, with the annotations that matter
for the alert-consensus tests:

- fill colour  = the vehicle's current decision (categorical palette)
- thick dark ring = direct witness
- red outer ring  = decision disagrees with the current ground truth
- dashed grey halo = this vehicle rotated its ephemeral id this round
- faint lines      = beacons heard this round (toggle)
- bottom strip     = fraction-correct timeline with the alert-change marker

Written by the scenario test runner (`run_consensus.py --html`). One file,
no external requests, works from file://.
"""
from __future__ import annotations

import json

# categorical palette (validated); decision d -> _CAT[d % 8]
_CAT = ["#2a78d6", "#1baf7a", "#eda100", "#008300",
        "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]

_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
 body { font: 14px system-ui, sans-serif; margin: 16px; color: #26251e; background: #fbfaf7; }
 h1 { font-size: 17px; margin: 0 0 2px; }
 .sub { color: #6e6d66; font-size: 12px; margin-bottom: 10px; }
 #wrap { max-width: 980px; }
 canvas { display: block; background: #ffffff; border: 1px solid #e3e2dc; border-radius: 6px; }
 #controls { display: flex; gap: 10px; align-items: center; margin: 8px 0; flex-wrap: wrap; }
 button { font: inherit; padding: 3px 14px; border: 1px solid #c9c8c1; border-radius: 5px;
          background: #fff; cursor: pointer; }
 button:hover { background: #f0efec; }
 input[type=range] { flex: 1; min-width: 200px; }
 select { font: inherit; }
 .legend { display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; color: #4a493f;
           margin-top: 6px; align-items: center; }
 .legend span { display: inline-flex; align-items: center; gap: 5px; }
 .sw { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }
 #time { min-width: 110px; font-variant-numeric: tabular-nums; }
</style></head><body><div id="wrap">
<h1>__TITLE__</h1>
<div class="sub">__SUBTITLE__</div>
<canvas id="cv"></canvas>
<div id="controls">
 <button id="play">&#9654; play</button>
 <input type="range" id="scrub" min="0" value="0">
 <span id="time"></span>
 <select id="speed"><option value="1">1x</option><option value="2" selected>2x</option>
   <option value="4">4x</option></select>
 <label><input type="checkbox" id="links" checked> beacon links</label>
</div>
<canvas id="strip" height="64"></canvas>
<div class="legend">
 <span><b>fill = current decision:</b></span>
 __DECISION_SWATCHES__
 <span><span class="sw" style="background:#fff;border:3px solid #26251e"></span> witness</span>
 <span><span class="sw" style="background:#fff;border:2px solid #e34948"></span> wrong vs truth</span>
 <span><span class="sw" style="background:#fff;border:2px dashed #9a9a96"></span> EID rotated</span>
</div>
</div>
<script>
const D = __DATA__;
const CAT = __CAT__;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const strip = document.getElementById('strip'), sctx = strip.getContext('2d');
const scrub = document.getElementById('scrub'), playBtn = document.getElementById('play');
const timeEl = document.getElementById('time'), speedEl = document.getElementById('speed');
const linksEl = document.getElementById('links');

// ---- fit world -> canvas (uniform scale, padded) ----
let xs=[], ys=[];
for (const l of D.lanes) for (const p of l) { xs.push(p[0]); ys.push(p[1]); }
const x0=Math.min(...xs), x1=Math.max(...xs), y0=Math.min(...ys), y1=Math.max(...ys);
const W = 960, PAD = 26;
const aspect = Math.min(Math.max((y1-y0+40)/(x1-x0+40), 0.22), 1.0);
const H = Math.round(W * aspect);
cv.width = W; cv.height = H; strip.width = W;
const s = Math.min((W-2*PAD)/(x1-x0+1e-9), (H-2*PAD)/(y1-y0+1e-9));
const ox = (W - s*(x1-x0))/2, oy = (H + s*(y1-y0))/2;
const X = x => ox + s*(x - x0), Y = y => oy - s*(y - y0);

scrub.max = D.frames.length - 1;
let f = 0, playing = false, acc = 0, last = 0;

function drawFrame(i) {
  const fr = D.frames[i];
  ctx.clearRect(0, 0, W, H);
  ctx.lineWidth = 1; ctx.strokeStyle = '#e3e2dc';           // roads
  for (const l of D.lanes) {
    ctx.beginPath();
    l.forEach((p, k) => k ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])));
    ctx.stroke();
  }
  if (linksEl.checked) {                                    // heard-beacon links
    ctx.strokeStyle = 'rgba(120,120,115,0.18)';
    for (const [a, b] of fr.e) {
      ctx.beginPath();
      ctx.moveTo(X(fr.v[a].x), Y(fr.v[a].y)); ctx.lineTo(X(fr.v[b].x), Y(fr.v[b].y));
      ctx.stroke();
    }
  }
  for (const v of fr.v) {
    const px = X(v.x), py = Y(v.y);
    if (v.rot) {                                            // EID rotation halo
      ctx.setLineDash([3, 3]); ctx.strokeStyle = '#9a9a96'; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(px, py, 12, 0, 7); ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.beginPath(); ctx.arc(px, py, 7, 0, 7);              // body, tinted by decision
    ctx.fillStyle = CAT[v.d % CAT.length]; ctx.fill();
    if (v.w) { ctx.lineWidth = 3; ctx.strokeStyle = '#26251e'; ctx.stroke(); }
    if (!v.ok) {                                            // disagrees with truth
      ctx.lineWidth = 2; ctx.strokeStyle = '#e34948';
      ctx.beginPath(); ctx.arc(px, py, 10, 0, 7); ctx.stroke();
    }
  }
  ctx.fillStyle = '#4a493f'; ctx.font = '12px system-ui';
  ctx.fillText('truth: D' + fr.gt + '   correct: ' + Math.round(100*fr.fc) + '%', 10, 16);
  timeEl.textContent = 't = ' + fr.t.toFixed(0) + ' s  (' + i + '/' + (D.frames.length-1) + ')';
  drawStrip(i);
}

function drawStrip(i) {                                     // fraction-correct timeline
  const n = D.frames.length, h = strip.height;
  sctx.clearRect(0, 0, W, h);
  sctx.strokeStyle = '#e3e2dc'; sctx.strokeRect(0.5, 0.5, W-1, h-1);
  const sx = k => k/(n-1) * (W-16) + 8, sy = v => h - 8 - v*(h-20);
  if (D.switch_i >= 0) {                                    // alert-change marker
    sctx.setLineDash([4,3]); sctx.strokeStyle = '#9a9a96';
    sctx.beginPath(); sctx.moveTo(sx(D.switch_i), 4); sctx.lineTo(sx(D.switch_i), h-4);
    sctx.stroke(); sctx.setLineDash([]);
  }
  sctx.strokeStyle = '#2a78d6'; sctx.lineWidth = 1.5; sctx.beginPath();
  D.frames.forEach((fr, k) => k ? sctx.lineTo(sx(k), sy(fr.fc)) : sctx.moveTo(sx(k), sy(fr.fc)));
  sctx.stroke();
  sctx.fillStyle = '#26251e';                               // playhead
  sctx.beginPath(); sctx.arc(sx(i), sy(D.frames[i].fc), 3.5, 0, 7); sctx.fill();
  sctx.fillStyle = '#6e6d66'; sctx.font = '11px system-ui';
  sctx.fillText('fraction of uninformed vehicles at the correct decision', 10, 14);
}

function tick(ts) {
  if (playing) {
    acc += (ts - last) * Number(speedEl.value);
    while (acc > 120) { acc -= 120; f = (f + 1) % D.frames.length; }
    scrub.value = f; drawFrame(f);
  }
  last = ts; requestAnimationFrame(tick);
}
playBtn.onclick = () => { playing = !playing; playBtn.innerHTML = playing ? '&#10074;&#10074; pause' : '&#9654; play'; };
scrub.oninput = () => { f = Number(scrub.value); drawFrame(f); };
linksEl.onchange = () => drawFrame(f);
strip.onclick = ev => { f = Math.round((ev.offsetX-8)/(W-16)*(D.frames.length-1));
                        f = Math.min(Math.max(f,0), D.frames.length-1); scrub.value=f; drawFrame(f); };
drawFrame(0); requestAnimationFrame(tick);
</script></body></html>
"""


def write_html(path: str, title: str, subtitle: str, lanes, frames,
               switch_i: int, n_decisions: int):
    """lanes: list of (M,2) polylines. frames: list of dicts
    {t, gt, fc, v:[{x,y,d,w,ok,rot}], e:[[i,j]..]} (e indexes into v)."""
    data = {"lanes": [[[round(float(x), 1), round(float(y), 1)] for x, y in l]
                      for l in lanes],
            "frames": frames, "switch_i": switch_i}
    sw = "".join(f'<span><span class="sw" style="background:{_CAT[d % len(_CAT)]}">'
                 f'</span>D{d}</span>'
                 for d in range(n_decisions + 1))
    html = (_TEMPLATE
            .replace("__TITLE__", title)
            .replace("__SUBTITLE__", subtitle)
            .replace("__DECISION_SWATCHES__", sw)
            .replace("__DATA__", json.dumps(data, separators=(",", ":")))
            .replace("__CAT__", json.dumps(_CAT)))
    with open(path, "w") as fh:
        fh.write(html)

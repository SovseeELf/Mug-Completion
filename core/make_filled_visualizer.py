#!/usr/bin/env python
"""Generate a high-res vertical visualizer comparing original vs reconstructed beatmap.

Two side-by-side panels (original | reconstructed), vertical time axis, notes drawn
as horizontal bars spanning each column, adjustable window position/size.
"""
import json
import math
from pathlib import Path

KEYCOUNT = 4


def parse_hit_objects(path: Path):
    notes = []
    in_hit = False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n").rstrip("\r")
            if line.startswith("[") and line.endswith("]"):
                in_hit = line[1:-1].lower() == "hitobjects"
                continue
            if not in_hit or not line.strip():
                continue
            p = line.split(",")
            if len(p) < 4:
                continue
            x = int(p[0]); t = int(p[2]); typ = int(p[3])
            c = max(0, min(KEYCOUNT - 1, int(x / 512 * KEYCOUNT)))
            if typ & 128:
                end = int(p[5].split(":")[0]) if len(p) >= 6 and ":" in p[5] else t
                notes.append({"t": t, "c": c, "end": end, "type": "hold"})
            else:
                notes.append({"t": t, "c": c, "type": "tap"})
    return sorted(notes, key=lambda n: n["t"])


def parse_timing_points(path: Path) -> list[dict]:
    """Read valid osu! uninherited timing points for beat-grid rendering."""
    points_by_offset = {}
    in_timing_points = False
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as source:
            for line in source:
                raw = line.strip()
                if raw.startswith("[") and raw.endswith("]"):
                    in_timing_points = raw[1:-1].lower() == "timingpoints"
                    continue
                if not in_timing_points or not raw or raw.startswith("//"):
                    continue
                fields = raw.split(",")
                if len(fields) < 2:
                    continue
                try:
                    offset_ms = float(fields[0])
                    beat_length_ms = float(fields[1])
                    meter = int(fields[2]) if len(fields) > 2 and fields[2] else 4
                    uninherited = int(fields[6]) if len(fields) > 6 and fields[6] else 1
                except (TypeError, ValueError, OverflowError):
                    continue
                if (not math.isfinite(offset_ms) or not math.isfinite(beat_length_ms)
                        or beat_length_ms <= 0 or meter <= 0 or uninherited != 1):
                    continue
                points_by_offset[offset_ms] = {
                    "offset_ms": offset_ms,
                    "beat_length_ms": beat_length_ms,
                    "meter": meter,
                }
    except OSError:
        return []
    return [points_by_offset[offset] for offset in sorted(points_by_offset)]


def build_html(filled_notes, orig_notes, hole, duration, title, *, holes=None,
               timing_points=None) -> str:
    filled_json = json.dumps(filled_notes, separators=(",", ":"))
    orig_json = json.dumps(orig_notes, separators=(",", ":"))
    holes_json = json.dumps(holes if holes is not None else [hole])
    timing_points_json = json.dumps(timing_points or [], separators=(",", ":"))
    beat_grid_js = (Path(__file__).resolve().parent.parent / "static" / "beat_grid.js").read_text(encoding="utf-8")
    initial_start = max(0, hole[0] - 2000) / 1000
    initial_length = min(60, max(8, (hole[1] - hole[0] + 4000) / 1000))
    max_length = max(60, duration / 1000)

    return f"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>原谱 vs 重建谱</title>
<style>
  body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0; padding: 18px 24px; background: #12131a; color: #e8e8ee; }}
  h1 {{ font-size: 17px; margin: 0 0 2px; }}
  .sub {{ color: #8a8f9c; font-size: 12px; margin-bottom: 12px; }}
  .bar {{ display: flex; flex-wrap: wrap; gap: 16px; align-items: center; margin-bottom: 10px; }}
  .ctl {{ display: flex; align-items: center; gap: 6px; font-size: 12px; color: #b9bec9; }}
  input[type=range] {{ width: 220px; }}
  select {{ background:#202634; color:#e8e8ee; border:1px solid #424b62; border-radius:5px; padding:5px 7px; }}
  button {{ background:#252b3a; color:#e8e8ee; border:1px solid #424b62; border-radius:5px; padding:6px 10px; cursor:pointer; }}
  canvas {{ display: block; background: #1a1c24; border: 1px solid #2a2d3a; border-radius: 6px; }}
  .legend {{ display: flex; gap: 16px; margin: 10px 0; font-size: 12px; flex-wrap: wrap; }}
  .sw {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px; vertical-align: -1px; margin-right: 5px; }}
  .note {{ font-size: 13px; line-height: 1.7; color: #cdd2dd; background: #171922; border: 1px solid #272a36; border-radius: 8px; padding: 12px 14px; max-width: 1300px; }}
</style>
</head>
<body>
  <h1>原谱 vs 重建谱（补洞结果）</h1>
  <div class="sub">{title} · 下方时间较早，上方时间较晚 · 左=原谱 右=重建谱 · 4 列</div>

  <div class="bar">
    <div class="ctl">窗口起点(s)
      <input type="range" id="winStart" min="0" max="{duration/1000:.1f}" value="{initial_start:.1f}" step="0.1">
      <span id="winStartLbl"></span>
    </div>
    <div class="ctl">窗口大小(s)
      <input type="range" id="winLen" min="1" max="{max_length:.1f}" value="{initial_length:.1f}" step="0.1">
      <span id="winLenLbl"></span>
    </div>
    <label class="ctl" for="beatGrid">小节线
      <select id="beatGrid">
        <option value="off">关闭</option>
        <option value="1" selected>1/1（四分音符）</option>
        <option value="2">1/2（八分音符）</option>
        <option value="4">1/4（十六分音符）</option>
        <option value="8">1/8（三十二分音符）</option>
      </select>
    </label>
    <button id="focusHole">定位当前洞</button>
    <button id="fullHole">完整洞区间</button>
  </div>

  <canvas id="cv" width="1340" height="900"></canvas>

  <div class="legend">
    <span><span class="sw" style="background:#9aa3b2"></span>原谱岛内音符</span>
    <span><span class="sw" style="background:#e74c3c"></span>原谱洞内音符（被挖掉）</span>
    <span><span class="sw" style="background:#4a90d9"></span>重建谱岛（保留）</span>
    <span><span class="sw" style="background:#2ecc71"></span>重建谱洞（模型生成）</span>
    <span style="color:#8a8f9c">红色虚线 = 洞边界</span>
    <span style="color:#cbf36b">亮线 = 小节起点；细线 = 拍/子拍</span>
  </div>

  <div class="note">
    左半是<b>原谱</b>（完整，红=洞内被挖掉的音符），右半是<b>重建谱</b>（蓝=保留的岛，绿=模型补进洞的音符）。
    上下拖动滑块调整观察窗口的位置和大小。音符用横线（横条）表示，长条对应 hold 音符。
  </div>

<script>
{beat_grid_js}
const FILLED = {filled_json};
const ORIG = {orig_json};
const HOLE = {hole};
const HOLES = {holes_json};
const TIMING_POINTS = {timing_points_json};
const DURATION = {duration};

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
// Hi-DPI crisp rendering
const dpr = window.devicePixelRatio || 1;
let W = Math.max(280, Math.min(1340, window.innerWidth - 48));
let H = Math.max(440, Math.min(900, window.innerHeight - 260));
cv.width = W * dpr;
cv.height = H * dpr;
cv.style.width = W + 'px';
cv.style.height = H + 'px';
ctx.scale(dpr, dpr);

let colW = (W - 100) / 8;
const leftX = 50;            // left panel columns start
let rightX = 70 + colW * 4;  // right panel columns start
const panelColX = (panel, c) => panel + c * colW;
const x0 = (panel, c) => panelColX(panel, c) + 5;
let barW = colW - 10;

// y maps time to canvas: earlier time = bottom (notes fall top->bottom in mania),
// so later time is higher up.
const y = t => H - (t - (+document.getElementById('winStart').value * 1000)) / (+document.getElementById('winLen').value * 1000) * (H - 36);

function inHole(t) {{ return HOLES.some(h => t > h[0] && t < h[1]); }}

function drawNote(n, panelX, color) {{
  ctx.save();
  ctx.beginPath(); ctx.rect(panelX, 32, colW * 4, H - 32); ctx.clip();
  ctx.fillStyle = color;
  const px = x0(panelX, n.c);
  if (n.type === 'hold') {{
    const yTop = y(n.end);      // later time -> higher up
    const yBot = y(n.t);        // earlier time -> lower down
    ctx.fillRect(px, yTop, barW, Math.max(6, yBot - yTop));
  }} else {{
    ctx.fillRect(px, y(n.t) - 4, barW, 8);
  }}
  ctx.restore();
}}

function drawPanel(panelX, label) {{
  ctx.fillStyle = '#8a8f9c'; ctx.font = '13px sans-serif'; ctx.textAlign = 'center';
  ctx.fillText(label, panelX + 2 * colW, 20);
  for (let c = 0; c < 4; c++) {{
    const px = panelColX(panelX, c);
    ctx.fillStyle = (c % 2 === 0) ? '#1d1f28' : '#20232d';
    ctx.fillRect(px, 30, colW - 4, H - 30);
    ctx.fillStyle = '#6a6f7c'; ctx.font = '11px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('列' + (c+1), px + (colW-4)/2, 26);
  }}
}}

function draw() {{
  const winStart = +document.getElementById('winStart').value * 1000;
  const winLen = +document.getElementById('winLen').value * 1000;
  document.getElementById('winStartLbl').textContent = (winStart/1000).toFixed(1);
  document.getElementById('winLenLbl').textContent = (winLen/1000).toFixed(1);
  const winEnd = winStart + winLen;

  ctx.clearRect(0, 0, W, H);
  drawPanel(leftX, '原谱');
  drawPanel(rightX, '重建谱');

  // time ticks + gridlines
  ctx.textAlign = 'right'; ctx.font = '11px sans-serif'; ctx.fillStyle = '#6a6f7c';
  const stepSec = Math.max(1, Math.round(winLen / 1000 / 10));
  for (let s = Math.floor(winStart / 1000 / stepSec) * stepSec; s <= winEnd/1000; s += stepSec) {{
    const py = y(s*1000);
    if (py < 30 || py > H) continue;
    ctx.fillText(s + 's', 50, py + 3);
    ctx.strokeStyle = '#23252f';
    ctx.beginPath(); ctx.moveTo(56, py); ctx.lineTo(W - 6, py); ctx.stroke();
  }}

  // hole band (both panels)
  for (const hole of HOLES) {{
    if (hole[1] <= winStart || hole[0] >= winEnd) continue;
    const y0 = Math.max(32, y(hole[1])), y1 = Math.min(H, y(hole[0]));
    ctx.fillStyle = 'rgba(231,76,60,0.07)';
    ctx.fillRect(56, y0, W - 62, y1 - y0);
    ctx.strokeStyle = 'rgba(231,76,60,0.6)';
    ctx.setLineDash([4,4]);
    for (const b of hole) {{
      if (b >= winStart && b <= winEnd) {{
        ctx.beginPath(); ctx.moveTo(56, y(b)); ctx.lineTo(W-6, y(b)); ctx.stroke();
      }}
    }}
    ctx.setLineDash([]);
  }}

  const gridDivision = document.getElementById('beatGrid').value;
  if (gridDivision !== 'off') {{
    FIMBeatGrid.draw(ctx, TIMING_POINTS, winStart, winEnd, y, 56, W - 6, Number(gridDivision));
  }}

  // left panel: original notes
  for (const n of ORIG) {{
    if ((n.end ?? n.t) < winStart || n.t > winEnd) continue;
    const color = inHole(n.t) ? '#e74c3c' : '#9aa3b2';
    drawNote(n, leftX, color);
  }}

  // right panel: reconstructed notes
  for (const n of FILLED) {{
    if ((n.end ?? n.t) < winStart || n.t > winEnd) continue;
    const color = inHole(n.t) ? '#2ecc71' : '#4a90d9';
    drawNote(n, rightX, color);
  }}
}}

document.getElementById('winStart').addEventListener('input', draw);
document.getElementById('winLen').addEventListener('input', draw);
document.getElementById('beatGrid').addEventListener('change', draw);
let focusIndex = 0;
document.getElementById('focusHole').addEventListener('click', () => {{
  const h = HOLES[focusIndex++ % HOLES.length];
  document.getElementById('winStart').value = Math.max(0, h[0] - 2000) / 1000;
  document.getElementById('winLen').value = Math.min(60, (h[1] - h[0] + 4000) / 1000);
  draw();
}});
document.getElementById('fullHole').addEventListener('click', () => {{
  const start = Math.min(...HOLES.map(h => h[0]));
  const end = Math.max(...HOLES.map(h => h[1]));
  document.getElementById('winStart').value = Math.max(0, start - 1000) / 1000;
  document.getElementById('winLen').value = (end - start + 2000) / 1000;
  draw();
}});
window.addEventListener('resize', () => {{
  W = Math.max(280, Math.min(1340, window.innerWidth - 48));
  H = Math.max(440, Math.min(900, window.innerHeight - 260));
  colW = (W - 100) / 8; rightX = 70 + colW * 4; barW = colW - 10;
  cv.width = W * dpr; cv.height = H * dpr;
  cv.style.width = W + 'px'; cv.style.height = H + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); draw();
}});

// Mouse wheel: scroll moves the window position, Ctrl+wheel zooms (window size).
document.addEventListener('wheel', (e) => {{
  e.preventDefault();
  const ws = +document.getElementById('winStart').value * 1000;
  const wl = +document.getElementById('winLen').value * 1000;
  const dir = e.deltaY > 0 ? 1 : -1;
  if (e.ctrlKey) {{
    // zoom: scroll down = zoom out (bigger window)
    const limit = +document.getElementById('winLen').max;
    const newLen = Math.max(1000, Math.min(limit * 1000, wl * (dir > 0 ? 1.25 : 0.8)));
    document.getElementById('winLen').value = Math.max(1, Math.min(limit, Math.round(newLen / 100) * 0.1));
  }} else {{
    // scroll: scroll down = go earlier (window moves toward start of song)
    const newStart = ws - dir * wl * 0.1;
    const maxStart = (DURATION - wl) / 1000;
    document.getElementById('winStart').value = Math.max(0, Math.min(maxStart, newStart / 1000));
  }}
  draw();
}}, {{ passive: false }});

draw();
document.getElementById('beatGrid').disabled = TIMING_POINTS.length === 0;
</script>
</body>
</html>"""


def main() -> None:
    base = Path(__file__).resolve().parent.parent
    data_dir = base.parent / "mapperator_mania4k" / "data" / "2314605"
    filled = data_dir / "beatmap082720d9c1fb45a589ca1ebcc0afe822.osu"
    orig = data_dir / "Kobaryo - Radical Jinja (OxalicAcid) [Suiten Ippeki].osu"
    hole = [59940, 120040]

    if not filled.exists():
        cands = sorted(filled.parent.glob("beatmap*.osu"), key=lambda p: p.stat().st_mtime)
        if cands:
            filled = cands[-1]

    fn = parse_hit_objects(filled)
    on = parse_hit_objects(orig)
    duration = max((n.get("end", n["t"]) for n in fn), default=0)

    out = base / "filled_visualizer.html"
    out.write_text(build_html(
        fn, on, hole, duration,
        f"{orig.name} · 洞 [{hole[0]/1000:.0f}s, {hole[1]/1000:.0f}s]",
        timing_points=parse_timing_points(orig),
    ), encoding="utf-8")
    print(f"wrote {out} (filled {len(fn)} notes, orig {len(on)} notes, duration {duration}ms)")


if __name__ == "__main__":
    main()

/* gap·fill studio — user-facing single-page client for fill_webui.py.
   Defaults: recommended checkpoint, FP32 precision, 1× decoder LoRA.
   Coarse/fine region focus: drag/resize on the overview strip (coarse) and
   drag boundary handles directly on the 4K playfield (fine, beat-snapped). */
(() => {
  'use strict';

  // ─── utilities ────────────────────────────────────────────
  const $ = (id) => document.getElementById(id);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const ACTIVE = new Set(['queued', 'running', 'cancelling', 'finalizing']);
  const TERMINAL = new Set(['done', 'done_empty', 'cancelled', 'error']);
  const noteKey = (n) => `${n.t}|${n.c}`;
  const noteEnd = (n) => (n.type === 'hold' ? Math.max(n.t, n.end ?? n.t) : n.t);
  const pad = (n, w = 2) => String(n).padStart(w, '0');
  const fmtClock = (ms) => {
    const neg = ms < 0, n = Math.round(Math.abs(ms || 0));
    return `${neg ? '−' : ''}${Math.floor(n / 60000)}:${pad(Math.floor(n / 1000) % 60)}.${pad(n % 1000, 3)}`;
  };
  const fmtShort = (ms) => { const n = Math.max(0, Math.round((ms || 0) / 1000)); return `${Math.floor(n / 60)}:${pad(n % 60)}`; };
  const fmtSec = (ms) => `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)}s`;
  const fmtElapsed = (s) => { s = Math.max(0, Math.floor(s)); const m = Math.floor(s / 60); return m ? `${m}m ${pad(s % 60)}s` : `${s}s`; };
  const parseClock = (text) => {
    const v = String(text).trim().replace('：', ':');
    if (!v) return NaN;
    const m = v.match(/^(?:(\d+):)?(\d+(?:\.\d+)?)$/);
    if (!m) return NaN;
    return Math.round(((Number(m[1] || 0) * 60) + Number(m[2])) * 1000);
  };
  const samePath = (a, b) => !!a && !!b && a.replace(/\\/g, '/').toLowerCase() === b.replace(/\\/g, '/').toLowerCase();
  const basename = (p) => String(p || '').split(/[\\/]/).pop();
  const mergeRanges = (ranges) => {
    const out = [];
    for (const [a, b] of ranges.map((r) => r.map(Math.round)).sort((x, y) => x[0] - y[0])) {
      if (b <= a) continue;
      if (out.length && a <= out.at(-1)[1]) out.at(-1)[1] = Math.max(out.at(-1)[1], b);
      else out.push([a, b]);
    }
    return out;
  };
  const lowerBound = (arr, t) => { let lo = 0, hi = arr.length; while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m].t < t) lo = m + 1; else hi = m; } return lo; };
  const escapeHtml = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  const LS = {
    get(k, d) { try { const v = localStorage.getItem('studio.u.' + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
    set(k, v) { try { localStorage.setItem('studio.u.' + k, JSON.stringify(v)); } catch { /* private mode */ } },
  };
  const deviceId = (() => {
    let id = LS.get('device');
    if (!/^[A-Za-z0-9_-]{1,80}$/.test(id || '')) { id = 'studio-' + Math.random().toString(36).slice(2, 12); LS.set('device', id); }
    return id;
  })();

  async function api(url, { method = 'GET', json, body, timeout = 20000, retries, signal } = {}) {
    const canRetry = retries ?? (method === 'GET' || url === '/api/inspect' || url === '/api/refine' || url === '/api/upload' ? 3 : 1);
    const delays = [250, 600, 1200];
    for (let attempt = 0; ; attempt++) {
      const ctrl = new AbortController();
      const onAbort = () => ctrl.abort();
      if (signal) {
        if (signal.aborted) throw Object.assign(new Error('Aborted'), { name: 'AbortError' });
        signal.addEventListener('abort', onAbort, { once: true });
      }
      const timer = setTimeout(() => ctrl.abort(), timeout);
      const opts = { method, signal: ctrl.signal, cache: 'no-store', headers: {} };
      if (json !== undefined) { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(json); }
      else if (body) opts.body = body;
      try {
        const res = await fetch(url, opts);
        if ((res.status === 502 || res.status === 503 || res.status === 504) && attempt < canRetry) {
          await sleep(delays[attempt] || 1200);
          continue;
        }
        const text = await res.text();
        let data;
        try { data = text ? JSON.parse(text) : {}; } catch { data = { message: text.replace(/<[^>]+>/g, ' ').trim().slice(0, 160) }; }
        if (!res.ok) { const e = new Error(data?.message || `请求失败（${res.status}）`); e.status = res.status; e.data = data; throw e; }
        return data;
      } catch (e) {
        if (signal?.aborted) throw Object.assign(new Error('Aborted'), { name: 'AbortError' });
        if (e instanceof TypeError && attempt < canRetry) {
          await sleep(delays[attempt] || 1200);
          continue;
        }
        if (e.name === 'AbortError') throw new Error('请求超时，服务可能正忙，请稍后重试');
        if (e instanceof TypeError) throw new Error('无法连接到服务（请确认 WebUI 服务正在运行）');
        throw e;
      } finally {
        clearTimeout(timer);
        if (signal) signal.removeEventListener('abort', onAbort);
      }
    }
  }

  function toast(message, kind = '') {
    const el = document.createElement('div');
    el.className = `toast ${kind}`;
    el.textContent = message;
    $('toasts').append(el);
    setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 320); }, kind === 'error' ? 5000 : 3200);
  }

  // ─── state ────────────────────────────────────────────────
  const saved = LS.get('settings', {});
  const S = {
    source: null,
    view: null,
    job: null,
    lastRun: null,
    progress: {},
    maxPct: 0,
    previewVersion: -1,
    jobStarted: null,
    gapMode: 'auto',
    manualGaps: [],
    selections: [],
    lastRefined: null,     // { parentJobId, regions } for one-click retry
    checkpoints: [],
    recommended: null,
    health: {}, connected: true,
    cursor: 0, windowMs: clamp((saved.windowVersion >= 2 ? saved.windowMs : null) || 1200, 400, 20000),
    division: (saved.divisionVersion >= 2 ? saved.division : null) ?? '4', follow: saved.follow ?? true,
    hitsound: saved.hitsound ?? true,
    hitsoundVol: clamp(saved.hitsoundVol ?? 50, 0, 100),
    selectMode: false,
    audioDur: 0, submitting: false, loadingSource: false,
  };
  let R = { notes: [], gen: [], maxHold: 0, genCount: 0, maxGenT: 0, holes: [], timing: [], duration: 0, version: 0 };

  // ─── derived chart data ───────────────────────────────────
  const threshold = () => clamp(Number($('gapThreshold').value) || 1.5, 0.1, 600);
  function estimateGaps() {
    if (!S.source) return [];
    const th = threshold() * 1000;
    const iv = S.source.notes.map((n) => [n.t, noteEnd(n)]).sort((a, b) => a[0] - b[0]);
    const gaps = []; let cur = 0;
    for (const [a, b] of iv) { if (a - cur >= th) gaps.push([cur, a]); cur = Math.max(cur, b); }
    const end = S.audioDur || 0;
    if (end && end - cur >= th) gaps.push([cur, Math.round(end)]);
    return gaps;
  }
  const plannedGaps = () => (S.gapMode === 'manual' ? mergeRanges(S.manualGaps) : estimateGaps());

  function editableKind() {
    if (canRefine()) return 'selection';
    if (S.source && !S.job && !S.view?.live && S.gapMode === 'manual') return 'gap';
    return null;
  }
  function editableRegions() {
    const k = editableKind();
    return k === 'selection' ? S.selections : k === 'gap' ? S.manualGaps : [];
  }

  function rebuild() {
    let notes = [], baseline = [], holes = [], timing = [], duration = 0;
    if (S.view) {
      notes = S.view.filled_notes || [];
      baseline = (S.source && samePath(S.view.rootPath, S.source.osuPath)) ? S.source.notes : (S.view.orig_notes || []);
      holes = S.view.holes?.length ? S.view.holes : (S.view.live ? plannedGaps() : []);
      timing = S.view.timing_points?.length ? S.view.timing_points : (S.source?.timing || []);
      duration = Math.max(S.view.duration || 0, S.audioDur || 0);
    } else if (S.source) {
      notes = baseline = S.source.notes; holes = plannedGaps(); timing = S.source.timing;
      duration = Math.max(S.source.duration || 0, S.audioDur || 0);
    }
    const base = new Set(baseline.map(noteKey));
    let maxHold = 0, genCount = 0, maxGenT = 0;
    const gen = notes.map((n) => {
      maxHold = Math.max(maxHold, noteEnd(n) - n.t);
      const g = !base.has(noteKey(n));
      if (g) { genCount++; maxGenT = Math.max(maxGenT, n.t); }
      return g;
    });
    duration = Math.max(duration, ...holes.map((h) => h[1]), ...S.selections.map((h) => h[1]), 1000);
    R = { notes, gen, maxHold, genCount, maxGenT, holes, timing, duration, version: R.version + 1 };
    requestDraw();
  }

  // ─── progress computation (fixes 0% bug) ──────────────────
  function computePercent() {
    const p = S.progress || {};
    const phase = p.phase;
    if (phase === 'complete') return 100;
    if (['queued', 'loading_model', 'preparing', 'preparing_references', 'references_ready', 'generating'].includes(phase)) {
      return null;
    }
    // 1. Prefer valid backend percent (guard against null/undefined!)
    if (p.percent !== null && p.percent !== undefined && p.percent !== '' && Number.isFinite(Number(p.percent))) {
      const v = clamp(Number(p.percent), 0, 99.9);
      S.maxPct = Math.max(S.maxPct, v);
      return S.maxPct;
    }
    // 2. Fallback: compute from confirmed music time across holes
    const holes = R.holes?.length ? R.holes : plannedGaps();
    if (holes.length) {
      const durs = holes.map(([a, b]) => Math.max(0, b - a));
      const total = durs.reduce((s, d) => s + d, 0);
      if (total > 0) {
        if (phase === 'finalizing') { S.maxPct = Math.max(S.maxPct, 99); return S.maxPct; }
        if (p.tail_repair) { S.maxPct = Math.max(S.maxPct, 98); return S.maxPct; }
        const idx = clamp((Number(p.current_hole) || 1) - 1, 0, holes.length - 1);
        const [a, b] = holes[idx];
        const cursors = [p.current_time_ms, p.frame_start_ms, R.maxGenT > a ? R.maxGenT : null]
          .filter((x) => x != null && Number.isFinite(Number(x)))
          .map(Number);
        const cur = cursors.length ? Math.max(...cursors) : a;
        const doneBefore = durs.slice(0, idx).reduce((s, d) => s + d, 0);
        const elapsed = doneBefore + clamp(cur - a, 0, b - a);
        const pct = clamp((elapsed / total) * 100, 0, 99.5);
        S.maxPct = Math.max(S.maxPct, pct);
        return S.maxPct;
      }
    }
    return S.maxPct > 0 ? S.maxPct : null;
  }

  // ─── playfield renderer (细准焦) ──────────────────────────
  const pf = { canvas: $('playfield'), ctx: $('playfield').getContext('2d'), w: 0, h: 0, dpr: 1, hoverHandle: null };
  const ov = { canvas: $('overview'), ctx: $('overview').getContext('2d'), w: 0, h: 0, dpr: 1, bins: null, binsKey: '', hoverX: null, hoverHandle: null };
  const patterns = new WeakMap();
  function hatch(ctx, alpha) {
    const key = `h${alpha}`; let map = patterns.get(ctx);
    if (!map) { map = {}; patterns.set(ctx, map); }
    if (!map[key]) {
      const c = document.createElement('canvas'); c.width = c.height = 8;
      const g = c.getContext('2d'); g.strokeStyle = `rgba(236,230,218,${alpha})`; g.lineWidth = 1;
      g.beginPath(); g.moveTo(-2, 10); g.lineTo(10, -2); g.moveTo(6, 10); g.lineTo(10, 6); g.moveTo(-2, 2); g.lineTo(2, -2); g.stroke();
      map[key] = ctx.createPattern(c, 'repeat');
    }
    return map[key];
  }
  function sizeCanvas(o) {
    const r = o.canvas.getBoundingClientRect();
    o.dpr = Math.min(2.5, window.devicePixelRatio || 1);
    o.w = Math.max(1, r.width); o.h = Math.max(1, r.height);
    const W = Math.round(o.w * o.dpr), H = Math.round(o.h * o.dpr);
    if (o.canvas.width !== W || o.canvas.height !== H) { o.canvas.width = W; o.canvas.height = H; }
  }
  function pfGeom() {
    const axis = 54, right = 14;
    const lanesX = axis, lanesW = Math.max(40, pf.w - axis - right), laneW = lanesW / 4;
    const judgeY = pf.h - Math.max(58, pf.h * 0.13);
    const ppm = pf.h / S.windowMs;
    const y = (t) => judgeY - (t - S.cursor) * ppm;
    const t = (yy) => S.cursor + (judgeY - yy) / ppm;
    return { axis, lanesX, lanesW, laneW, judgeY, ppm, y, t, t0: t(pf.h), t1: t(0) };
  }
  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }
  function idleNotes(now) {
    const sub = 60000 / 148 / 2, list = [];
    const hash = (k) => { let x = (k * 2654435761) >>> 0; x ^= x >>> 15; x = Math.imul(x, 2246822519) >>> 0; x ^= x >>> 13; return x >>> 0; };
    for (let k = Math.floor((now - 3000) / sub); k <= Math.ceil((now + S.windowMs) / sub); k++) {
      const h = hash(k + 7);
      if (h % 5 === 0 || (h >> 4) % 3 === 0) continue;
      const t = k * sub, c = h % 4, hold = (h >> 8) % 13 === 0;
      list.push({ t, c, type: hold ? 'hold' : 'tap', end: hold ? t + sub * (2 + (h >> 12) % 4) : t, g: (h >> 6) % 6 === 0 });
      if ((h >> 10) % 9 === 0) list.push({ t, c: (c + 2) % 4, type: 'tap', g: false });
    }
    return list;
  }

  function drawBoundaryPill(ctx, lanesX, lanesW, yy, label, color, active) {
    if (yy < 10 || yy > pf.h - 10) return;
    ctx.font = '500 9.5px "JetBrains Mono", monospace';
    const w = ctx.measureText(label).width + 14;
    const x = lanesX + lanesW - w - 4, h = 17, ry = clamp(yy - h / 2, 4, pf.h - h - 4);
    ctx.fillStyle = active ? color : 'rgba(16,16,18,.9)';
    roundRect(ctx, x, ry, w, h, 4); ctx.fill();
    ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.stroke();
    ctx.fillStyle = active ? '#0b0d04' : color;
    ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.fillText(label, x + 7, ry + h / 2 + 0.5);
    ctx.textBaseline = 'alphabetic';
  }

  function drawPlayfield(now) {
    const { ctx } = pf;
    ctx.setTransform(pf.dpr, 0, 0, pf.dpr, 0, 0);
    ctx.clearRect(0, 0, pf.w, pf.h);
    const idle = !S.source && !S.view;
    if (idle) S.cursor = now;
    const g = pfGeom();
    const { lanesX, lanesW, laneW, judgeY, y } = g;

    // lanes
    for (let i = 0; i < 4; i++) {
      ctx.fillStyle = i % 2 ? 'rgba(236,230,218,.022)' : 'rgba(236,230,218,.035)';
      ctx.fillRect(lanesX + i * laneW, 0, laneW, pf.h);
    }
    ctx.fillStyle = 'rgba(236,230,218,.06)';
    for (let i = 1; i < 4; i++) ctx.fillRect(Math.round(lanesX + i * laneW), 0, 1, pf.h);
    ctx.fillStyle = 'rgba(236,230,218,.14)';
    ctx.fillRect(lanesX - 1, 0, 1, pf.h); ctx.fillRect(lanesX + lanesW, 0, 1, pf.h);

    if (!idle) {
      // gaps
      const manualEditable = editableKind() === 'gap';
      R.holes.forEach(([a, b], i) => {
        if (b < g.t0 || a > g.t1) return;
        const ya = y(a), yb = y(b);
        ctx.fillStyle = 'rgba(236,230,218,.024)'; ctx.fillRect(lanesX, yb, lanesW, ya - yb);
        ctx.fillStyle = hatch(ctx, 0.075); ctx.fillRect(lanesX, yb, lanesW, ya - yb);
        const hA = manualEditable && (pf.hoverHandle?.index === i && pf.hoverHandle?.edge === 0 || drag.pfEdge?.index === i && drag.pfEdge?.edge === 0);
        const hB = manualEditable && (pf.hoverHandle?.index === i && pf.hoverHandle?.edge === 1 || drag.pfEdge?.index === i && drag.pfEdge?.edge === 1);
        ctx.fillStyle = hA ? '#c6f432' : 'rgba(236,230,218,.4)';
        ctx.fillRect(lanesX, Math.round(ya) - (hA ? 1 : 0), lanesW, hA ? 2.5 : 1);
        ctx.fillStyle = hB ? '#c6f432' : 'rgba(236,230,218,.4)';
        ctx.fillRect(lanesX, Math.round(yb) - (hB ? 1 : 0), lanesW, hB ? 2.5 : 1);
        if (manualEditable) {
          drawBoundaryPill(ctx, lanesX, lanesW, ya, `起点 ${fmtClock(a)}`, '#ece6da', hA);
          drawBoundaryPill(ctx, lanesX, lanesW, yb, `终点 ${fmtClock(b)}`, '#ece6da', hB);
        } else if (ya > 14 && ya < pf.h) {
          ctx.font = '500 9.5px "JetBrains Mono", monospace'; ctx.textAlign = 'right'; ctx.fillStyle = 'rgba(236,230,218,.5)';
          ctx.fillText(`GAP ${pad(i + 1)} ↑`, lanesX + lanesW - 6, ya - 5);
        }
      });

      const chunk = S.view?.live ? S.view.active_chunk : null;
      if (chunk && chunk[1] > g.t0 && chunk[0] < g.t1) {
        const ya = y(chunk[0]), yb = y(chunk[1]);
        const grad = ctx.createLinearGradient(0, yb, 0, ya);
        grad.addColorStop(0, 'rgba(198,244,50,0)'); grad.addColorStop(1, 'rgba(198,244,50,.07)');
        ctx.fillStyle = grad; ctx.fillRect(lanesX, yb, lanesW, ya - yb);
      }

      // refinement selections with fine-focus draggable boundary handles
      const selEditable = editableKind() === 'selection';
      const sels = [...S.selections, ...(drag.sel ? [drag.sel] : [])];
      sels.forEach(([a0, b0], i) => {
        const a = Math.min(a0, b0), b = Math.max(a0, b0);
        if (b < g.t0 || a > g.t1) return;
        const ya = y(a), yb = y(b);
        ctx.fillStyle = 'rgba(255,107,69,.12)'; ctx.fillRect(lanesX, yb, lanesW, ya - yb);
        const hA = selEditable && i < S.selections.length && (pf.hoverHandle?.index === i && pf.hoverHandle?.edge === 0 || drag.pfEdge?.index === i && drag.pfEdge?.edge === 0);
        const hB = selEditable && i < S.selections.length && (pf.hoverHandle?.index === i && pf.hoverHandle?.edge === 1 || drag.pfEdge?.index === i && drag.pfEdge?.edge === 1);
        ctx.fillStyle = hA ? '#ff9b7d' : 'rgba(255,107,69,.92)';
        ctx.fillRect(lanesX, Math.round(ya) - (hA ? 1 : 0), lanesW, hA ? 3 : 1.8);
        ctx.fillStyle = hB ? '#ff9b7d' : 'rgba(255,107,69,.92)';
        ctx.fillRect(lanesX, Math.round(yb) - (hB ? 1 : 0), lanesW, hB ? 3 : 1.8);
        drawBoundaryPill(ctx, lanesX, lanesW, ya, `起点 ${fmtClock(a)}`, '#ff6b45', hA);
        drawBoundaryPill(ctx, lanesX, lanesW, yb, `终点 ${fmtClock(b)}`, '#ff6b45', hB);
      });

      // beat grid
      if (S.division !== 'off' && R.timing.length && globalThis.FIMBeatGrid) {
        const lines = FIMBeatGrid.getGridLines(R.timing, g.t0, g.t1, Number(S.division));
        for (const l of lines) {
          if (!l.isBeat && l.stepMs * g.ppm < 7) continue;
          ctx.fillStyle = l.isMeasure ? 'rgba(236,230,218,.24)' : l.isBeat ? 'rgba(236,230,218,.1)' : 'rgba(236,230,218,.045)';
          ctx.fillRect(lanesX, Math.round(y(l.timeMs)), lanesW, l.isMeasure ? 1.25 : 1);
        }
      }
    }

    // time axis
    const steps = [50, 100, 200, 250, 500, 1000, 2000, 5000, 10000];
    const step = steps.find((s) => s * g.ppm >= 46) || 10000;
    ctx.font = '400 10px "JetBrains Mono", monospace'; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    if (!idle) {
      for (let t = Math.ceil(g.t0 / step) * step; t <= g.t1; t += step) {
        const yy = Math.round(y(t));
        const major = t % (step * 2) === 0;
        ctx.fillStyle = major ? 'rgba(236,230,218,.42)' : 'rgba(236,230,218,.2)';
        ctx.fillRect(lanesX - (major ? 8 : 5), yy, major ? 8 : 5, 1);
        if (major && t >= 0) ctx.fillText(step < 1000 ? fmtClock(t).slice(0, -2) : fmtShort(t), lanesX - 12, yy);
      }
    }
    ctx.textBaseline = 'alphabetic';

    // notes
    let list, flags;
    if (idle) { list = idleNotes(now); flags = list.map((n) => n.g); }
    else {
      const from = lowerBound(R.notes, g.t0 - R.maxHold - 50), to = lowerBound(R.notes, g.t1 + 50);
      list = R.notes.slice(from, to); flags = R.gen.slice(from, to);
    }
    const headH = clamp(laneW * 0.15, 6, 12), inset = Math.max(3, laneW * 0.07);
    const colour = (gen, a) => (gen ? `rgba(198,244,50,${a})` : idle ? `rgba(236,230,218,${a * 0.28})` : `rgba(236,230,218,${a})`);
    for (let i = 0; i < list.length; i++) {
      const n = list[i]; if (n.type !== 'hold' || noteEnd(n) <= n.t) continue;
      const x = lanesX + n.c * laneW, top = y(noteEnd(n)), bot = y(n.t);
      if (bot < -20 || top > pf.h + 20) continue;
      ctx.fillStyle = colour(flags[i], 0.2);
      ctx.fillRect(x + laneW * 0.2, top, laneW * 0.6, bot - top);
      ctx.fillStyle = colour(flags[i], 0.6);
      ctx.fillRect(x + laneW * 0.2, top, laneW * 0.6, 2);
      ctx.fillRect(x + laneW * 0.2, top, 1, bot - top); ctx.fillRect(x + laneW * 0.8 - 1, top, 1, bot - top);
    }
    for (const pass of [false, true]) {
      if (pass) { ctx.shadowColor = 'rgba(198,244,50,.55)'; ctx.shadowBlur = idle ? 8 : 12; }
      for (let i = 0; i < list.length; i++) {
        if (flags[i] !== pass) continue;
        const n = list[i], yy = y(n.t);
        if (yy < -headH || yy > pf.h + headH) continue;
        ctx.fillStyle = colour(pass, 1);
        roundRect(ctx, lanesX + n.c * laneW + inset, yy - headH / 2, laneW - inset * 2, headH, Math.min(3, headH / 2));
        ctx.fill();
      }
      ctx.shadowBlur = 0; ctx.shadowColor = 'transparent';
    }

    // past shade, judge line, writing head
    const shade = ctx.createLinearGradient(0, judgeY, 0, pf.h);
    shade.addColorStop(0, 'rgba(10,10,11,.25)'); shade.addColorStop(1, 'rgba(10,10,11,.8)');
    ctx.fillStyle = shade; ctx.fillRect(lanesX, judgeY, lanesW, pf.h - judgeY);
    const top = ctx.createLinearGradient(0, 0, 0, 56);
    top.addColorStop(0, 'rgba(10,10,11,.85)'); top.addColorStop(1, 'rgba(10,10,11,0)');
    ctx.fillStyle = top; ctx.fillRect(0, 0, pf.w, 56);

    ctx.fillStyle = idle ? 'rgba(236,230,218,.35)' : 'rgba(236,230,218,.92)';
    ctx.fillRect(lanesX - 6, Math.round(judgeY) - 1, lanesW + 12, 2);
    ctx.beginPath(); ctx.moveTo(lanesX - 12, judgeY - 5); ctx.lineTo(lanesX - 5, judgeY); ctx.lineTo(lanesX - 12, judgeY + 5); ctx.fill();

    if (S.view?.live && !idle) {
      const gt = genCursor();
      if (gt != null && gt > g.t0 && gt < g.t1) {
        const yy = Math.round(y(gt));
        ctx.fillStyle = 'rgba(198,244,50,.9)';
        for (let x = lanesX; x < lanesX + lanesW; x += 7) ctx.fillRect(x, yy, 4, 1.5);
        ctx.font = '500 9.5px "JetBrains Mono", monospace'; ctx.textAlign = 'left';
        ctx.fillText('WRITING', lanesX + 6, yy - 6);
      }
    }
  }

  // ─── overview renderer (粗准焦) ───────────────────────────
  function densityBins(cols) {
    const key = `${R.version}|${cols}|${R.duration}`;
    if (ov.binsKey === key) return ov.bins;
    const base = new Float32Array(cols), gen = new Float32Array(cols);
    const per = R.duration / cols;
    R.notes.forEach((n, i) => { const b = clamp(Math.floor(n.t / per), 0, cols - 1); (R.gen[i] ? gen : base)[b]++; });
    let max = 1; for (let i = 0; i < cols; i++) max = Math.max(max, base[i] + gen[i]);
    ov.bins = { base, gen, max }; ov.binsKey = key;
    return ov.bins;
  }
  function drawOverview() {
    if ($('strip').hidden) return;
    const { ctx } = ov;
    ctx.setTransform(ov.dpr, 0, 0, ov.dpr, 0, 0);
    ctx.clearRect(0, 0, ov.w, ov.h);
    const ruler = 22, top = 12, bot = ov.h - ruler, D = R.duration;
    const x = (t) => (t / D) * ov.w;

    const manualEditable = editableKind() === 'gap';
    R.holes.forEach(([a, b], i) => {
      ctx.fillStyle = 'rgba(236,230,218,.03)'; ctx.fillRect(x(a), 0, x(b) - x(a), bot);
      ctx.fillStyle = hatch(ctx, 0.11); ctx.fillRect(x(a), 0, x(b) - x(a), bot);
      const hA = manualEditable && (ov.hoverHandle?.index === i && ov.hoverHandle?.edge === 0 || drag.ovEdge?.index === i && drag.ovEdge?.edge === 0);
      const hB = manualEditable && (ov.hoverHandle?.index === i && ov.hoverHandle?.edge === 1 || drag.ovEdge?.index === i && drag.ovEdge?.edge === 1);
      ctx.fillStyle = hA ? '#c6f432' : 'rgba(236,230,218,.35)'; ctx.fillRect(Math.round(x(a)), 0, hA ? 2.5 : 1, bot);
      ctx.fillStyle = hB ? '#c6f432' : 'rgba(236,230,218,.35)'; ctx.fillRect(Math.round(x(b)), 0, hB ? 2.5 : 1, bot);
    });

    const cols = Math.max(20, Math.floor(ov.w / 3));
    const { base, gen, max } = densityBins(cols);
    const bw = ov.w / cols, hMax = bot - top;
    for (let i = 0; i < cols; i++) {
      const hb = Math.sqrt(base[i] / max) * hMax, hg = Math.sqrt((base[i] + gen[i]) / max) * hMax;
      if (hb > 0) { ctx.fillStyle = 'rgba(236,230,218,.36)'; ctx.fillRect(i * bw, bot - hb, Math.max(1, bw - 1), hb); }
      if (gen[i] > 0) { ctx.fillStyle = 'rgba(198,244,50,.92)'; ctx.fillRect(i * bw, bot - hg, Math.max(1, bw - 1), hg - hb); }
    }

    const chunk = S.view?.live ? S.view.active_chunk : null;
    if (chunk) { ctx.fillStyle = 'rgba(198,244,50,.12)'; ctx.fillRect(x(chunk[0]), 0, Math.max(2, x(chunk[1]) - x(chunk[0])), bot); }

    const selEditable = editableKind() === 'selection';
    const sels = [...S.selections, ...(drag.ovSel ? [drag.ovSel] : [])];
    sels.forEach(([a0, b0], i) => {
      const a = Math.min(a0, b0), b = Math.max(a0, b0);
      ctx.fillStyle = 'rgba(255,107,69,.22)'; ctx.fillRect(x(a), 0, Math.max(2, x(b) - x(a)), bot);
      const hA = selEditable && i < S.selections.length && (ov.hoverHandle?.index === i && ov.hoverHandle?.edge === 0 || drag.ovEdge?.index === i && drag.ovEdge?.edge === 0);
      const hB = selEditable && i < S.selections.length && (ov.hoverHandle?.index === i && ov.hoverHandle?.edge === 1 || drag.ovEdge?.index === i && drag.ovEdge?.edge === 1);
      ctx.fillStyle = hA ? '#ffb29a' : 'rgba(255,107,69,.95)'; ctx.fillRect(Math.round(x(a)), 0, hA ? 3 : 1.8, bot);
      ctx.fillStyle = hB ? '#ffb29a' : 'rgba(255,107,69,.95)'; ctx.fillRect(Math.round(x(b)), 0, hB ? 3 : 1.8, bot);
    });

    // viewport bracket
    const g = pfGeom();
    const vx0 = x(Math.max(0, g.t0)), vx1 = Math.max(vx0 + 2, x(Math.min(D, g.t1)));
    ctx.fillStyle = 'rgba(236,230,218,.07)'; ctx.fillRect(vx0, 0, vx1 - vx0, bot);
    ctx.fillStyle = 'rgba(236,230,218,.55)';
    ctx.fillRect(vx0, 0, vx1 - vx0, 1.5); ctx.fillRect(vx0, bot - 1.5, vx1 - vx0, 1.5);

    if (S.view?.live) { const gt = genCursor(); if (gt != null) { ctx.fillStyle = 'rgba(198,244,50,1)'; ctx.fillRect(Math.round(x(gt)), 0, 1.5, bot); } }
    const px = Math.round(x(clamp(S.cursor, 0, D)));
    ctx.fillStyle = 'rgba(236,230,218,.95)'; ctx.fillRect(px, 0, 1.5, bot);
    ctx.beginPath(); ctx.moveTo(px - 5, 0); ctx.lineTo(px + 6.5, 0); ctx.lineTo(px + .75, 7); ctx.fill();

    // ruler
    ctx.fillStyle = 'rgba(236,230,218,.08)'; ctx.fillRect(0, bot, ov.w, 1);
    const stepS = [1, 2, 5, 10, 15, 30, 60, 120, 300].find((s) => (s * 1000 / D) * ov.w >= 70) || 300;
    ctx.font = '400 10px "JetBrains Mono", monospace'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    for (let t = 0; t <= D; t += stepS * 1000) {
      const xx = Math.round(x(t));
      ctx.fillStyle = 'rgba(236,230,218,.2)'; ctx.fillRect(xx, bot, 1, 5);
      ctx.fillStyle = 'rgba(236,230,218,.4)'; if (xx < ov.w - 30) ctx.fillText(fmtShort(t), xx + 4, bot + ruler / 2 + 1);
    }

    // hover readout
    if (ov.hoverX != null && !drag.ov && !drag.ovEdge) {
      const t = (ov.hoverX / ov.w) * D;
      ctx.fillStyle = 'rgba(236,230,218,.25)'; ctx.fillRect(Math.round(ov.hoverX), 0, 1, bot);
      const label = fmtClock(t); ctx.font = '500 10.5px "JetBrains Mono", monospace';
      const w = ctx.measureText(label).width + 12, lx = clamp(ov.hoverX + 8, 2, ov.w - w - 2);
      ctx.fillStyle = 'rgba(16,16,18,.92)'; roundRect(ctx, lx, 6, w, 20, 5); ctx.fill();
      ctx.fillStyle = '#ece6da'; ctx.fillText(label, lx + 6, 16.5);
    }
    ctx.textBaseline = 'alphabetic';
  }

  // ─── render loop ──────────────────────────────────────────
  let rafId = 0;
  function requestDraw() { if (!rafId) rafId = requestAnimationFrame(frame); }
  function genCursor() {
    const p = S.progress || {};
    if (p.current_time_ms != null && Number.isFinite(Number(p.current_time_ms))) return Number(p.current_time_ms);
    if (R.maxGenT > 0) return R.maxGenT;
    const chunk = S.view?.active_chunk;
    return chunk ? chunk[0] : (R.holes[0]?.[0] ?? null);
  }
  let lastFrameNow = 0;
  function frame(now) {
    rafId = 0;
    const dt = lastFrameNow ? clamp((now - lastFrameNow) / 1000, 0.001, 0.1) : 1 / 60;
    lastFrameNow = now;
    const playing = !audio.paused;
    let animate = playing || (!S.source && !S.view);
    if (playing) {
      S.cursor = audio.currentTime * 1000;
      scheduleHitsounds();
    } else if (S.view?.live && S.follow && !drag.pf && !drag.pfEdge) {
      const gt = genCursor();
      if (gt != null) {
        const target = gt - S.windowMs * 0.4, diff = target - S.cursor;
        if (Math.abs(diff) > 0.5) { S.cursor += diff * (1 - Math.exp(-dt * 12)); animate = true; }
      }
    }
    drawPlayfield(now);
    drawOverview();
    $('deckClock').textContent = fmtClock(Math.max(0, S.cursor));
    if (animate) requestDraw();
  }

  // ─── audio (Web Audio PCM decode + output-timestamp clock) ─
  // Decode once into PCM and seek by exact sample offset; drive the playfield
  // from AudioContext.getOutputTimestamp() so visuals match the speaker clock.
  class BufferedAudio {
    constructor() {
      this.native = new Audio();
      this.native.preload = 'metadata';
      this.listeners = new Map();
      this.position = 0; this.playing = false; this.ended = false;
      this.version = 0; this.request = 0; this.url = null;
      this.context = null; this.buffer = null; this.loading = null;
      this.source = null; this.anchor = 0; this.abort = null;
      this.native.addEventListener('loadedmetadata', () => { if (!this.buffer) this.emit('loadedmetadata'); });
    }
    addEventListener(type, fn) {
      if (!this.listeners.has(type)) this.listeners.set(type, []);
      this.listeners.get(type).push(fn);
    }
    emit(type) { for (const fn of this.listeners.get(type) || []) fn(); }
    get duration() { return this.buffer?.duration ?? this.native.duration; }
    get paused() { if (this.playing) void this.currentTime; return !this.playing; }
    setSource(url) {
      if (url === this.url) return;
      this.pause();
      this.version++;
      this.abort?.abort();
      this.buffer = null; this.loading = null;
      this.position = 0; this.ended = false;
      this.url = url || null;
      if (this.url) { this.native.src = this.url; this.native.load(); }
      else { this.native.removeAttribute('src'); this.native.load(); }
    }
    outputTime() {
      const ctx = this.context, stamp = ctx.getOutputTimestamp?.();
      if (stamp && stamp.performanceTime > 0 && Number.isFinite(stamp.contextTime)) {
        return Math.min(ctx.currentTime, stamp.contextTime + Math.max(0, performance.now() - stamp.performanceTime) / 1000);
      }
      return Math.max(0, ctx.currentTime - (ctx.outputLatency || ctx.baseLatency || 0));
    }
    get currentTime() {
      if (!this.playing) return this.position;
      const time = this.position + Math.max(0, this.outputTime() - this.anchor);
      if (Number.isFinite(this.duration) && time >= this.duration) {
        this.position = this.duration; this.playing = false; this.ended = true;
        this.stopSource(); this.emit('pause'); this.emit('ended');
        return this.position;
      }
      return time;
    }
    set currentTime(seconds) {
      const maxD = Number.isFinite(this.duration) ? this.duration : Infinity;
      const target = clamp(Number(seconds) || 0, 0, maxD);
      const resume = this.playing;
      this.stopSource();
      this.position = target; this.ended = false;
      if (resume && this.buffer) this.startSource();
    }
    stopSource() {
      if (this.source) {
        try { this.source.onended = null; this.source.stop(); this.source.disconnect(); } catch { /* already stopped */ }
        this.source = null;
      }
    }
    startSource() {
      const src = this.context.createBufferSource();
      src.buffer = this.buffer;
      src.connect(this.context.destination);
      this.anchor = this.context.currentTime;
      this.source = src; this.playing = true; this.ended = false;
      src.start(this.anchor, this.position);
    }
    async decode() {
      if (this.buffer) return;
      if (!this.loading) {
        const version = this.version, url = this.url;
        this.abort = new AbortController();
        this.loading = (async () => {
          const res = await fetch(url, { signal: this.abort.signal, cache: 'no-store' });
          if (!res.ok) throw new Error(`音频读取失败（${res.status}）`);
          const buf = await this.context.decodeAudioData(await res.arrayBuffer());
          if (version !== this.version) throw Object.assign(new Error('Audio changed'), { name: 'AbortError' });
          this.buffer = buf;
          this.emit('loadedmetadata');
        })();
      }
      const loading = this.loading;
      try { await loading; }
      catch (err) { if (this.loading === loading) this.loading = null; throw err; }
    }
    async play() {
      if (this.playing || !this.url) return;
      const req = ++this.request;
      const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
      this.context ||= new AudioCtx({ latencyHint: 'interactive' });
      await this.context.resume();
      await this.decode();
      if (req !== this.request) return;
      this.native.pause();
      if (Number.isFinite(this.duration) && this.position >= this.duration - 0.02) this.position = 0;
      this.startSource();
      this.emit('play');
    }
    pause() {
      ++this.request;
      const was = this.playing;
      if (was) this.position = this.currentTime;
      this.playing = false;
      this.stopSource();
      if (was) this.emit('pause');
    }
  }

  const audio = new BufferedAudio();
  let audioUrl = null;

  // ─── hitsound scheduler (osu!/Malody-style chord accenting)
  // Single notes play crisp hitnormal panned by lane; chords (2K/3K/4K)
  // layer per-lane stereo hits + clap/finish accents through a soft limiter.
  const LANE_PAN = [-0.28, -0.09, 0.09, 0.28];
  const hit = { buffers: null, loading: null, bus: null, masterGain: null, scheduledUntil: -Infinity, active: new Set() };
  function ensureHitBus() {
    if (hit.bus || !audio.context) return hit.bus;
    const comp = audio.context.createDynamicsCompressor();
    comp.threshold.value = -1.5;
    comp.knee.value = 3;
    comp.ratio.value = 10;
    comp.attack.value = 0.001;
    comp.release.value = 0.06;
    const master = audio.context.createGain();
    master.gain.value = S.hitsound ? S.hitsoundVol / 50 : 0;
    comp.connect(master);
    master.connect(audio.context.destination);
    hit.bus = comp;
    hit.masterGain = master;
    return comp;
  }
  async function ensureHitsound() {
    if (hit.buffers || !audio.context) return hit.buffers;
    if (!hit.loading) {
      hit.loading = (async () => {
        const load = async (url) => {
          try {
            const res = await fetch(url, { cache: 'no-cache' });
            if (!res.ok) return null;
            return await audio.context.decodeAudioData(await res.arrayBuffer());
          } catch (err) {
            console.warn('[hitsound] decode failed:', url, err);
            return null;
          }
        };
        const [normal, clap, finish] = await Promise.all([
          load('/static/studio/hitsound.wav?v=4'),
          load('/static/studio/hitsound_clap.wav?v=4'),
          load('/static/studio/hitsound_finish.wav?v=4'),
        ]);
        if (!normal) { hit.loading = null; return null; }
        hit.buffers = { normal, clap, finish };
        return hit.buffers;
      })().catch(() => { hit.loading = null; return null; });
    }
    return hit.loading;
  }
  function clearHitsounds() {
    for (const node of hit.active) { try { node.stop(); node.disconnect(); } catch { /* ended */ } }
    hit.active.clear();
    hit.scheduledUntil = -Infinity;
  }
  function triggerSample(ctx, bus, buffer, when, volume, pan = 0) {
    if (!buffer || volume <= 0) return;
    const src = ctx.createBufferSource();
    const gain = ctx.createGain();
    src.buffer = buffer;
    gain.gain.value = volume;
    let tail = gain;
    src.connect(gain);
    if (pan && typeof ctx.createStereoPanner === 'function') {
      const panner = ctx.createStereoPanner();
      panner.pan.value = pan;
      gain.connect(panner);
      tail = panner;
    }
    tail.connect(bus);
    hit.active.add(src);
    src.onended = () => {
      hit.active.delete(src);
      try { src.disconnect(); gain.disconnect(); if (tail !== gain) tail.disconnect(); } catch {}
    };
    src.start(Math.max(ctx.currentTime, when));
  }
  function chordDuckGain(t, chord, baseMs = 180) {
    const span = baseMs * 2.5;
    let j = lowerBound(R.notes, t - span);
    const limit = t + span;
    let pressure = 0;
    while (j < R.notes.length && R.notes[j].t <= limit) {
      const rt = R.notes[j].t;
      let count = 0;
      while (j < R.notes.length && R.notes[j].t === rt) { count++; j++; }
      if (count > chord) {
        const d = Math.abs(rt - t) / baseMs;
        const w = Math.exp(-0.5 * d * d);
        const p = (count - chord) * w;
        if (p > pressure) pressure = p;
      }
    }
    return pressure > 0 ? Math.max(0.38, Math.pow(0.66, pressure)) : 1;
  }
  function scheduleHitsounds() {
    if (!S.hitsound || !audio.playing || !audio.context || !hit.buffers || !R.notes.length) return;
    const ctx = audio.context, bus = ensureHitBus(), { normal, clap, finish } = hit.buffers;
    const curMs = audio.currentTime * 1000;
    const lookaheadMs = 140;
    const fromMs = Math.max(curMs - 15, hit.scheduledUntil);
    const toMs = curMs + lookaheadMs;
    if (toMs <= fromMs) return;
    let i = lowerBound(R.notes, fromMs);
    while (i < R.notes.length && R.notes[i].t <= toMs) {
      const t = R.notes[i].t;
      const lanes = [];
      while (i < R.notes.length && R.notes[i].t === t) { lanes.push(R.notes[i].c); i++; }
      if (t <= hit.scheduledUntil) continue;
      const when = audio.anchor + (t / 1000 - audio.position);
      if (when < ctx.currentTime - 0.025) continue;
      const chord = lanes.length;
      const duck = chordDuckGain(t, chord, 180);
      if (chord === 1) {
        triggerSample(ctx, bus, normal, when, 0.28 * duck, LANE_PAN[lanes[0]] ?? 0);
      } else {
        const perLane = (chord === 2 ? 0.36 : chord === 3 ? 0.42 : 0.48) * duck;
        for (const c of lanes) triggerSample(ctx, bus, normal, when, perLane, LANE_PAN[c] ?? 0);
        if (clap) triggerSample(ctx, bus, clap, when, (chord === 2 ? 0.40 : chord === 3 ? 0.62 : 0.85) * duck, 0);
        if (finish && chord >= 3) triggerSample(ctx, bus, finish, when, (chord === 3 ? 0.48 : 0.82) * duck, 0);
      }
    }
    hit.scheduledUntil = toMs;
  }
  function syncHitsoundGain() {
    const vol = $('hitsoundVol');
    vol.value = String(S.hitsoundVol);
    vol.disabled = !S.hitsound;
    paintRange(vol);
    $('hitsoundVolValue').textContent = S.hitsound ? `${S.hitsoundVol}%` : '关';
    if (hit.masterGain && audio.context) {
      hit.masterGain.gain.setTargetAtTime(S.hitsound ? S.hitsoundVol / 50 : 0, audio.context.currentTime, 0.01);
    }
  }
  function setHitsound(on) {
    S.hitsound = !!on;
    $('hitsoundBtn').setAttribute('aria-pressed', String(S.hitsound));
    syncHitsoundGain();
    if (!S.hitsound) clearHitsounds();
    else if (audio.playing) { hit.scheduledUntil = audio.currentTime * 1000; void ensureHitsound().then(scheduleHitsounds); }
    saveSettings();
  }
  function setHitsoundVol(val) {
    S.hitsoundVol = clamp(Math.round(Number(val) || 0), 0, 100);
    if (S.hitsoundVol > 0 && !S.hitsound) {
      S.hitsound = true;
      $('hitsoundBtn').setAttribute('aria-pressed', 'true');
    }
    syncHitsoundGain();
    saveSettings();
  }

  function setAudio(url) {
    if (url === audioUrl) return;
    clearHitsounds();
    audioUrl = url || null;
    audio.setSource(audioUrl);
    $('playBtn').disabled = !audioUrl;
  }
  audio.addEventListener('loadedmetadata', () => {
    if (Number.isFinite(audio.duration)) { S.audioDur = Math.round(audio.duration * 1000); rebuild(); renderGaps(); renderHero(); renderRun(); }
  });
  audio.addEventListener('play', () => {
    $('playBtn').setAttribute('aria-pressed', 'true');
    clearHitsounds();
    hit.scheduledUntil = audio.position * 1000 - 1;
    if (S.hitsound) void ensureHitsound().then(scheduleHitsounds);
    requestDraw();
  });
  audio.addEventListener('pause', () => {
    clearHitsounds();
    $('playBtn').setAttribute('aria-pressed', 'false');
    requestDraw();
  });
  async function togglePlay() {
    if (!audioUrl) return;
    if (audio.paused) {
      try {
        audio.currentTime = clamp(S.cursor, 0, (S.audioDur || 1e9)) / 1000;
        await audio.play();
      } catch (e) { if (e.name !== 'AbortError') toast(`无法播放：${e.message}`, 'error'); }
    } else audio.pause();
  }
  function seek(t, { stopFollow = true, pause = true } = {}) {
    if (pause && !audio.paused) audio.pause();
    S.cursor = clamp(t, -1000, R.duration + 1000);
    if (!audio.paused) {
      clearHitsounds();
      audio.currentTime = Math.max(0, S.cursor) / 1000;
      hit.scheduledUntil = audio.position * 1000 - 1;
      if (S.hitsound) scheduleHitsounds();
    }
    if (stopFollow && S.view?.live && S.follow) setFollow(false);
    requestDraw();
  }
  function setFollow(on) { S.follow = on; $('follow').checked = on; saveSettings(); requestDraw(); }
  function currentAudioUrl() { return S.view?.job_id ? `/api/audio/${S.view.job_id}` : S.source?.audioUrl || null; }

  // ─── coarse & fine focus interaction ──────────────────────
  const drag = { pf: null, pfEdge: null, sel: null, ov: null, ovEdge: null, ovSel: null };
  const snap = (t, ev) => {
    const clamped = clamp(t, 0, R.duration);
    if (ev?.altKey || S.division === 'off' || !R.timing.length || !globalThis.FIMBeatGrid) return Math.round(clamped);
    const line = FIMBeatGrid.nearestGridLine(R.timing, clamped, Number(S.division));
    return Math.round(clamp(line ? line.timeMs : clamped, 0, R.duration));
  };

  function hitPlayfieldEdge(yy) {
    const kind = editableKind();
    if (!kind) return null;
    const list = editableRegions(), g = pfGeom();
    let best = null;
    list.forEach(([a, b], index) => {
      for (const [edge, t] of [[0, a], [1, b]]) {
        const dist = Math.abs(g.y(t) - yy);
        if (dist <= 11 && (!best || dist < best.dist)) best = { kind, index, edge, dist };
      }
    });
    return best;
  }
  function hitOverviewEdge(xx) {
    const kind = editableKind();
    if (!kind || !R.duration) return null;
    const list = editableRegions();
    let best = null;
    list.forEach(([a, b], index) => {
      for (const [edge, t] of [[0, a], [1, b]]) {
        const dist = Math.abs((t / R.duration) * ov.w - xx);
        if (dist <= 8 && (!best || dist < best.dist)) best = { kind, index, edge, dist };
      }
    });
    return best;
  }
  function updateEdgeValue(kind, index, edge, newT) {
    const list = kind === 'selection' ? S.selections : S.manualGaps;
    const item = list[index];
    if (!item) return;
    item[edge] = clamp(Math.round(newT), 0, R.duration);
    if (item[0] > item[1]) {
      [item[0], item[1]] = [item[1], item[0]];
      if (drag.pfEdge && drag.pfEdge.index === index) drag.pfEdge.edge = 1 - drag.pfEdge.edge;
      if (drag.ovEdge && drag.ovEdge.index === index) drag.ovEdge.edge = 1 - drag.ovEdge.edge;
    }
    rebuild();
    if (kind === 'selection') renderRefine(); else renderGaps();
  }
  function commitEdgeEdit(kind) {
    if (kind === 'selection') S.selections = mergeRanges(S.selections);
    else if (kind === 'gap') S.manualGaps = mergeRanges(S.manualGaps);
    onRegionsChanged();
  }

  function hitEditableRegion(t) {
    if (!editableKind()) return -1;
    return editableRegions().findIndex(([a, b]) => t >= a && t <= b);
  }
  function hideRegionTip() { const el = $('regionTip'); if (el) el.hidden = true; }
  function updateRegionTip(e, inRegion) {
    const el = $('regionTip');
    if (!el) return;
    if (!inRegion) { el.hidden = true; return; }
    el.hidden = false;
    const x = Math.min(window.innerWidth - el.offsetWidth - 10, e.clientX + 14);
    const y = Math.max(8, e.clientY - 30);
    el.style.left = `${Math.max(8, x)}px`;
    el.style.top = `${y}px`;
  }

  // Playfield (细准焦)
  pf.canvas.addEventListener('wheel', (e) => {
    if (!S.source && !S.view) return;
    e.preventDefault();
    hideRegionTip();
    if (e.ctrlKey || e.metaKey) { zoom(e.deltaY > 0 ? 1.15 : 1 / 1.15); return; }
    const delta = (e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY);
    seek(S.cursor - (delta / 100) * S.windowMs * 0.14);
  }, { passive: false });
  pf.canvas.addEventListener('pointerdown', (e) => {
    if ((!S.source && !S.view) || e.button !== 0) return;
    hideRegionTip();
    if (!audio.paused) audio.pause();
    pf.canvas.setPointerCapture(e.pointerId);
    const g = pfGeom(), r = pf.canvas.getBoundingClientRect(), yy = e.clientY - r.top;
    const edge = hitPlayfieldEdge(yy);
    if (edge) {
      drag.pfEdge = { kind: edge.kind, index: edge.index, edge: edge.edge };
      pf.canvas.classList.add('resizing');
      return;
    }
    if ((e.shiftKey || S.selectMode) && regionTarget()) {
      if (!S.selectMode) setSelectMode(true);
      const t = snap(g.t(yy), e); drag.sel = [t, t]; pf.canvas.classList.add('selecting');
    } else drag.pf = { y: yy, cursor: S.cursor, moved: false };
  });
  pf.canvas.addEventListener('pointermove', (e) => {
    const r = pf.canvas.getBoundingClientRect(), yy = e.clientY - r.top, g = pfGeom();
    if (drag.pfEdge) {
      updateEdgeValue(drag.pfEdge.kind, drag.pfEdge.index, drag.pfEdge.edge, snap(g.t(yy), e));
      return;
    }
    if (drag.sel) { drag.sel[1] = snap(g.t(yy), e); requestDraw(); return; }
    if (drag.pf) {
      if (Math.abs(yy - drag.pf.y) > 3) drag.pf.moved = true;
      if (drag.pf.moved) seek(drag.pf.cursor + (yy - drag.pf.y) / g.ppm);
      return;
    }
    const edge = hitPlayfieldEdge(yy);
    const changed = (pf.hoverHandle?.index !== edge?.index || pf.hoverHandle?.edge !== edge?.edge);
    pf.hoverHandle = edge;
    pf.canvas.classList.toggle('resizing', !!edge);
    pf.canvas.classList.toggle('selecting', !edge && S.selectMode && !!regionTarget());
    updateRegionTip(e, !edge && hitEditableRegion(g.t(yy)) >= 0);
    if (changed) requestDraw();
  });
  pf.canvas.addEventListener('pointerleave', () => {
    hideRegionTip();
    if (pf.hoverHandle) { pf.hoverHandle = null; pf.canvas.classList.remove('resizing'); requestDraw(); }
  });
  pf.canvas.addEventListener('contextmenu', (e) => {
    const kind = editableKind();
    if (!kind) return;
    const r = pf.canvas.getBoundingClientRect(), t = pfGeom().t(e.clientY - r.top);
    const list = editableRegions();
    const i = list.findIndex(([a, b]) => t >= a && t <= b);
    if (i < 0) return;
    e.preventDefault(); list.splice(i, 1); hideRegionTip(); onRegionsChanged();
  });
  const endPf = (e) => {
    const r = pf.canvas.getBoundingClientRect(), yy = e.clientY - r.top;
    if (drag.pfEdge) {
      const kind = drag.pfEdge.kind; drag.pfEdge = null; pf.canvas.classList.remove('resizing');
      commitEdgeEdit(kind);
    } else if (drag.sel) {
      const [a, b] = drag.sel; drag.sel = null;
      pf.canvas.classList.toggle('selecting', S.selectMode && !!regionTarget());
      if (Math.abs(b - a) >= 40) addRegion([Math.min(a, b), Math.max(a, b)]);
    } else if (drag.pf) {
      if (!drag.pf.moved) seek(pfGeom().t(yy));
      drag.pf = null;
    }
    requestDraw();
  };
  pf.canvas.addEventListener('pointerup', endPf);
  pf.canvas.addEventListener('pointercancel', () => { drag.pf = null; drag.pfEdge = null; drag.sel = null; pf.canvas.classList.remove('resizing'); requestDraw(); });

  // Overview (粗准焦)
  const ovTime = (e) => { const r = ov.canvas.getBoundingClientRect(); return clamp((e.clientX - r.left) / r.width, 0, 1) * R.duration; };
  ov.canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    hideRegionTip();
    if (!audio.paused) audio.pause();
    ov.canvas.setPointerCapture(e.pointerId);
    const r = ov.canvas.getBoundingClientRect(), xx = e.clientX - r.left;
    const edge = hitOverviewEdge(xx);
    if (edge) {
      drag.ovEdge = { kind: edge.kind, index: edge.index, edge: edge.edge };
      ov.canvas.classList.add('resizing');
      return;
    }
    drag.ov = { x: e.clientX, t: ovTime(e), moved: false };
  });
  ov.canvas.addEventListener('pointermove', (e) => {
    const r = ov.canvas.getBoundingClientRect(), xx = e.clientX - r.left;
    ov.hoverX = xx;
    if (drag.ovEdge) {
      const t = snap(ovTime(e), e);
      updateEdgeValue(drag.ovEdge.kind, drag.ovEdge.index, drag.ovEdge.edge, t);
      seek(t - S.windowMs * 0.25);
      return;
    }
    if (drag.ov) {
      if (Math.abs(e.clientX - drag.ov.x) > 4 && regionTarget()) {
        drag.ov.moved = true;
        if (!S.selectMode) setSelectMode(true);
      }
      if (drag.ov.moved) drag.ovSel = [snap(drag.ov.t, e), snap(ovTime(e), e)];
      requestDraw(); return;
    }
    const edge = hitOverviewEdge(xx);
    ov.hoverHandle = edge;
    ov.canvas.classList.toggle('resizing', !!edge);
    updateRegionTip(e, !edge && hitEditableRegion(ovTime(e)) >= 0);
    requestDraw();
  });
  ov.canvas.addEventListener('pointerleave', () => { hideRegionTip(); ov.hoverX = null; ov.hoverHandle = null; ov.canvas.classList.remove('resizing'); requestDraw(); });
  ov.canvas.addEventListener('pointerup', (e) => {
    if (drag.ovEdge) {
      const kind = drag.ovEdge.kind; drag.ovEdge = null; ov.canvas.classList.remove('resizing');
      commitEdgeEdit(kind);
    } else if (drag.ov) {
      if (drag.ov.moved && drag.ovSel) {
        const [a, b] = drag.ovSel;
        if (Math.abs(b - a) >= 40) {
          addRegion([Math.min(a, b), Math.max(a, b)]);
          seek(Math.min(a, b) - S.windowMs * 0.15);
        }
      } else seek(ovTime(e) - S.windowMs * 0.3);
      drag.ov = null; drag.ovSel = null;
    }
    requestDraw();
  });
  ov.canvas.addEventListener('contextmenu', (e) => {
    const t = ovTime(e);
    const kind = editableKind();
    if (!kind) return;
    const list = editableRegions();
    const i = list.findIndex(([a, b]) => t >= a && t <= b);
    if (i < 0) return;
    e.preventDefault(); list.splice(i, 1); hideRegionTip(); onRegionsChanged();
  });

  function canRefine() { return !!(S.view && !S.view.live && S.view.source_sha256 && !isBusy()); }
  function regionTarget() {
    if (canRefine()) return 'selection';
    if (S.source && !S.job && !S.view?.live) return 'gap';
    return null;
  }
  function addRegion(region) {
    const target = regionTarget();
    if (target === 'selection') { S.selections = mergeRanges([...S.selections, region]); }
    else if (target === 'gap') {
      if (S.gapMode !== 'manual') { setGapMode('manual', { silent: true }); toast('已切换为手动指定区间'); }
      S.manualGaps = mergeRanges([...S.manualGaps, region]);
    } else return;
    setSelectMode(true);
    onRegionsChanged();
  }
  function clearEditableRegions() {
    const kind = editableKind();
    let changed = false;
    if (kind === 'selection' && S.selections.length) { S.selections = []; changed = true; }
    else if (kind === 'gap' && S.manualGaps.length) { S.manualGaps = []; changed = true; }
    if (changed) { hideRegionTip(); onRegionsChanged(); }
  }
  function setSelectMode(on) {
    S.selectMode = !!on && !!regionTarget();
    $('selectModeBtn').setAttribute('aria-pressed', String(S.selectMode));
    pf.canvas.classList.toggle('selecting', S.selectMode);
  }
  function onRegionsChanged() { rebuild(); renderGaps(); renderRefine(); renderHero(); renderRun(); saveDraft(); }

  // ─── controls ─────────────────────────────────────────────
  function zoom(factor) {
    S.windowMs = clamp(Math.round(S.windowMs * factor / 50) * 50, 400, 20000);
    $('zoomValue').textContent = `${(S.windowMs / 1000).toFixed(S.windowMs < 1000 ? 2 : 1)}s`;
    saveSettings(); requestDraw();
  }
  function paintRange(input) {
    const min = Number(input.min), max = Number(input.max), v = Number(input.value);
    input.style.setProperty('--p', `${((v - min) / (max - min)) * 100}%`);
  }
  function syncSliders() {
    $('tempValue').textContent = Number($('temperature').value).toFixed(2);
    paintRange($('temperature'));
  }
  function saveSettings() {
    LS.set('settings', {
      checkpoint: $('checkpoint').value,
      temperature: $('temperature').value, threshold: $('gapThreshold').value,
      exportOsz: $('exportOsz').checked, exportMcz: $('exportMcz').checked,
      fixedSeed: $('fixedSeed').checked, windowMs: S.windowMs, windowVersion: 2, division: S.division, divisionVersion: 2, follow: S.follow, hitsound: S.hitsound, hitsoundVol: S.hitsoundVol,
    });
  }
  function saveSession() {
    LS.set('session', {
      jobId: S.job?.id || S.view?.job_id || null,
      source: S.source ? { osuPath: S.source.osuPath, audioPath: S.source.audioPath || '', name: S.source.name } : null,
      rootPath: S.view?.rootPath || S.source?.osuPath || null,
      audioPath: S.view?.audioPath || S.source?.audioPath || '',
      cursor: Math.round(S.cursor || 0),
      selections: S.selections,
      manualGaps: S.manualGaps,
      gapMode: S.gapMode,
      lastRefined: S.lastRefined,
      savedAt: Date.now(),
    });
  }
  function saveDraft() { saveSession(); }
  function applySettings() {
    const s = saved;
    if (s.temperature) $('temperature').value = clamp(Number(s.temperature), 0.5, 1.5);
    if (s.threshold) $('gapThreshold').value = s.threshold;
    if (s.exportOsz != null) $('exportOsz').checked = s.exportOsz;
    if (s.exportMcz != null) $('exportMcz').checked = s.exportMcz;
    if (s.fixedSeed != null) { $('fixedSeed').checked = s.fixedSeed; $('seedRow').hidden = !s.fixedSeed; }
    $('division').value = S.division; $('follow').checked = S.follow;
    $('hitsoundBtn').setAttribute('aria-pressed', String(S.hitsound));
    syncHitsoundGain();
    zoom(1); syncSliders();
  }

  const currentCheckpoint = () => S.checkpoints.find((c) => c.path === $('checkpoint').value) || null;
  const ckDisplay = (c) => {
    if (!c) return '';
    if (c.display_name) return c.display_name;
    const m = /[\\/]preserved_checkpoints[\\/](v\d+[^\\/]*)$/i.exec(String(c.path || ''));
    return m ? `Mug Completion ${c.name || m[1]}` : '';
  };
  const runName = (p) => { const parts = String(p).split(/[\\/]/); const i = parts.lastIndexOf('checkpoints'); return (i > 0 ? parts[i - 1] : parts.at(-2) || '').replace(/^p6_frozen_native_/, 'run '); };
  async function loadCheckpoints({ quiet = true } = {}) {
    const sel = $('checkpoint');
    try {
      const data = await api('/api/checkpoints', { timeout: 30000 });
      S.checkpoints = data.checkpoints || [];
      S.recommended = data.recommended;
      const previous = sel.value || saved.checkpoint;
      sel.replaceChildren();
      if (!S.checkpoints.length) sel.append(new Option('没有找到可用检查点', ''));
      const label = (c) => ckDisplay(c) || `${c.source || '检查点'} · ${c.step != null ? 'step ' + Number(c.step).toLocaleString() : c.name}${runName(c.path) ? ' · ' + runName(c.path) : ''}`;
      const rec = S.checkpoints.find((c) => c.path === S.recommended);
      if (rec) { const og = document.createElement('optgroup'); og.label = '推荐'; og.append(new Option('★ ' + label(rec), rec.path)); sel.append(og); }
      const groups = new Map();
      for (const c of S.checkpoints) { if (c === rec) continue; const k = ckDisplay(c) ? '其他版本' : (c.source || '其他'); if (!groups.has(k)) groups.set(k, []); groups.get(k).push(c); }
      for (const [k, items] of groups) { const og = document.createElement('optgroup'); og.label = k; items.forEach((c) => og.append(new Option(label(c), c.path))); sel.append(og); }
      sel.value = S.checkpoints.some((c) => c.path === previous) ? previous : (rec?.path || S.checkpoints[0]?.path || '');
      if (!quiet) toast(`找到 ${S.checkpoints.length} 个模型检查点`);
    } catch (e) {
      sel.replaceChildren(new Option('模型检查点读取失败', ''));
      if (!quiet) toast(e.message, 'error');
    }
    renderModel();
  }
  function renderModel() {
    const c = currentCheckpoint(), meta = $('ckMeta'), warn = $('ckWarn');
    if (c) {
      const date = c.modified ? new Date(c.modified * 1000).toLocaleString('zh-CN', { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '';
      const disp = ckDisplay(c);
      meta.innerHTML = disp
        ? [c.path === S.recommended ? '<b>推荐</b>' : '', escapeHtml(disp)].filter(Boolean).join(' · ')
        : [c.path === S.recommended ? '<b>推荐</b>' : '', escapeHtml(c.source || ''), c.step != null ? `step ${Number(c.step).toLocaleString()}` : '', date && `保存于 ${escapeHtml(date)}`].filter(Boolean).join(' · ');
      warn.hidden = !c.warning; warn.textContent = c.warning || '';
    } else { meta.textContent = '—'; warn.hidden = true; }
    renderRun();
  }

  // gaps
  function setGapMode(mode, { silent = false } = {}) {
    S.gapMode = mode;
    document.querySelectorAll('[data-gap-mode]').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.gapMode === mode)));
    if (!silent) onRegionsChanged(); else renderGaps();
  }
  function renderGaps() {
    const manual = S.gapMode === 'manual';
    $('autoFields').hidden = manual;
    $('manualHint').hidden = !manual;
    $('manualActions').hidden = !manual;
    const list = $('gapList'); list.replaceChildren();
    list.dataset.empty = !S.source ? '载入谱面后显示待写区间。' : manual ? '还没有区间。在上方全曲条拖动框选，或在左侧谱面开启「框选」即可添加。' : '没有超过阈值的空段。';
    const gaps = plannedGaps();
    gaps.forEach(([a, b], i) => {
      const li = document.createElement('li'); li.className = 'gap-item';
      if (manual) {
        li.innerHTML = `<span class="idx">${pad(i + 1)}</span><span class="edit"><input aria-label="开始" value="${fmtClock(a)}"><span>→</span><input aria-label="结束" value="${fmtClock(b)}"></span><span class="len">${fmtSec(b - a)}</span><button type="button" class="x-btn" aria-label="删除">×</button>`;
        const [ia, ib] = li.querySelectorAll('input');
        const commit = () => {
          const na = parseClock(ia.value), nb = parseClock(ib.value);
          if (!Number.isFinite(na) || !Number.isFinite(nb) || nb <= na) { toast('时间格式应为 m:ss.mmm，且结束晚于开始', 'error'); renderGaps(); return; }
          const merged = S.manualGaps.filter((_, j) => j !== i); merged.push([na, nb]);
          S.manualGaps = mergeRanges(merged); onRegionsChanged();
        };
        ia.addEventListener('change', commit); ib.addEventListener('change', commit);
        ia.addEventListener('focus', () => seek(a - S.windowMs * 0.15));
        ib.addEventListener('focus', () => seek(b - S.windowMs * 0.35));
        li.querySelector('.x-btn').onclick = () => { S.manualGaps.splice(i, 1); onRegionsChanged(); };
      } else {
        li.innerHTML = `<span class="idx">${pad(i + 1)}</span><span class="range" title="点击跳转预览">${fmtClock(a)} → ${fmtClock(b)}</span><span class="len">${fmtSec(b - a)}</span><span></span>`;
        li.querySelector('.range').onclick = () => seek(a - S.windowMs * 0.15);
      }
      list.append(li);
    });
    const total = gaps.reduce((s, [a, b]) => s + b - a, 0);
    $('gapSummary').textContent = S.source ? `${gaps.length} 段 · ${fmtSec(total)}${manual ? '' : ' · 预估'}` : '—';
  }

  // ─── hero / chrome rendering ──────────────────────────────
  function renderHero() {
    const has = !!(S.source || S.view);
    document.body.classList.toggle('is-empty', !has);
    document.body.classList.toggle('has-source', has);
    $('stats').hidden = !has; $('strip').hidden = !has;
    $('selectModeBtn').disabled = !regionTarget();
    if (!regionTarget() && S.selectMode) setSelectMode(false);
    if (!has) return;
    const meta = S.source?.meta || {};
    const name = S.source?.name || S.view?.title || '谱面';
    const title = meta.TitleUnicode || meta.Title || name.replace(/\.(osu|osz|mcz|zip)$/i, '');
    $('heroTitle').innerHTML = `${escapeHtml(title)}${meta.Version ? ` <em>[${escapeHtml(meta.Version)}]</em>` : ''}`;
    const artist = meta.ArtistUnicode || meta.Artist;
    $('heroSub').innerHTML = [artist && `<b>${escapeHtml(artist)}</b>`, meta.Creator && `谱师 ${escapeHtml(meta.Creator)}`,
      escapeHtml(basename(S.source?.osuPath || name))].filter(Boolean).join(' · ');
    $('heroKicker').textContent = S.view ? `№ 02 — ${S.view.live ? 'WRITING' : 'COMPLETED'}` : '№ 02 — SOURCE LOADED';
    $('crumbFile').textContent = name;
    const notes = S.view ? R.notes : S.source.notes;
    $('statNotes').innerHTML = `${notes.length.toLocaleString()}${R.genCount ? ` <small>+${R.genCount.toLocaleString()}</small>` : ''}`;
    $('statLength').textContent = fmtShort(Math.max(R.duration, S.audioDur));
    const bpms = [...new Set((R.timing || []).map((p) => Math.round(60000 / p.beat_length_ms)))].filter(Number.isFinite);
    $('statBpm').textContent = !bpms.length ? '—' : bpms.length === 1 ? bpms[0] : `${Math.min(...bpms)}–${Math.max(...bpms)}`;
    $('dropTitle').textContent = '更换谱面';
    $('dropSub').textContent = '拖入或点击选择 .mcz / .osz / .osu';
    $('stripHint').textContent = regionTarget() === 'selection'
      ? '拖动框选或调边界 · 左侧拖红线微调 · 右键删除'
      : regionTarget() === 'gap'
        ? '拖动框选或调边界 · 左侧拖边界微调 · 右键删除'
        : '点击定位';
  }

  function renderChip() {
    const h = S.health || {}, chip = $('chipService');
    const evaluation = h.training?.evaluation;
    const busy = h.inference_busy || !!S.job;
    if (!S.connected) { chip.dataset.state = 'warn'; chip.querySelector('b').textContent = '重连中'; }
    else if (evaluation) { chip.dataset.state = 'warn'; chip.querySelector('b').textContent = '服务繁忙'; }
    else if (busy) { chip.dataset.state = 'busy'; chip.querySelector('b').textContent = S.job ? '正在生成' : '其他任务生成中'; }
    else { chip.dataset.state = 'ok'; chip.querySelector('b').textContent = '服务就绪'; }
  }

  // ─── run console ──────────────────────────────────────────
  const isBusy = () => !!S.job || S.submitting || !!S.health.inference_busy;
  function phaseCopy(status, p) {
    const hole = p.total_holes ? `第 ${p.current_hole || 1}/${p.total_holes} 段` : '';
    const range = Number.isFinite(p.chunk_start_ms) && Number.isFinite(p.chunk_end_ms) ? `${fmtShort(p.chunk_start_ms)}–${fmtShort(p.chunk_end_ms)}` : '';
    const phase = status === 'cancelling' ? 'cancelling' : p.phase;
    const map = {
      queued: ['排队中', '等待开始'],
      loading_model: ['加载模型', '首次加载需几秒'],
      preparing: ['解析谱面', '确定待写区间'],
      preparing_references: ['分析参考段', '读取音频与原谱'],
      references_ready: ['分析完成', '准备生成'],
      generating: ['开始生成', '即将写入物件'],
      token: ['生成中', [hole, range].filter(Boolean).join(' · ')],
      chunk_running: ['生成中', [hole, range].filter(Boolean).join(' · ')],
      chunk_complete: ['生成中', hole],
      hole_complete: ['段落完成', hole],
      cancelling: ['正在停止', '保留当前进度'],
      repeat_check: ['检查残留空段', ''],
      finalizing: ['打包中', '生成导出文件'],
      complete: ['补全完成', ''],
    };
    let [title, detail] = map[phase] || ['处理中', ''];
    if (p.extra_fill_index > 0 && phase !== 'repeat_check' && phase !== 'cancelling' && phase !== 'finalizing' && phase !== 'complete') {
      title = `追加补全 · ${title}`;
    }
    if (p.tail_repair && phase === 'token') title = '收尾补全中';
    return [title, detail];
  }
  function renderRun() {
    const run = $('run'), num = $('runNumber'), unit = $('runUnit'), fig = $('runFigure'), bar = $('runBar');
    fig.classList.remove('indeterminate'); bar.parentElement.classList.remove('indeterminate');
    let state = 'idle', label = 'READY', phase = '载入谱面后即可开始。', detail = '';
    if (S.job) {
      state = 'running'; label = S.job.status === 'cancelling' ? 'STOPPING' : 'RUNNING';
      const pct = computePercent();
      if (pct != null) {
        num.textContent = Math.floor(pct); unit.textContent = '%';
        bar.style.width = `${clamp(pct, 0, 100)}%`;
      } else {
        num.textContent = '··'; unit.textContent = '';
        fig.classList.add('indeterminate'); bar.parentElement.classList.add('indeterminate');
      }
      [phase, detail] = phaseCopy(S.job.status, S.progress);
      if (R.genCount) detail = [detail, `已写 ${R.genCount.toLocaleString()} 个物件`].filter(Boolean).join(' · ');
    } else if (S.lastRun && S.view) {
      const r = S.lastRun;
      bar.style.width = r.status === 'done' ? '100%' : '0%';
      if (r.status === 'done' || r.status === 'done_empty') {
        state = 'done'; label = 'DONE'; num.textContent = `+${R.genCount.toLocaleString()}`; unit.textContent = 'notes';
        phase = r.status === 'done_empty' ? '没有需要补写的空段。' : `补全完成${r.elapsed ? ` · 用时 ${fmtElapsed(r.elapsed)}` : ''}`;
        detail = '可试听、下载或框选重写';
      } else if (r.status === 'cancelled') {
        state = 'error'; label = 'STOPPED'; num.textContent = `+${R.genCount.toLocaleString()}`; unit.textContent = 'notes';
        phase = '已停止，已保留当前进度。';
        detail = S.view.filled_path ? '可继续生成或局部重写' : '可重新开始';
      } else if (r.status === 'error') {
        state = 'error'; label = 'ERROR'; num.textContent = '×'; unit.textContent = '';
        phase = '生成中断。'; detail = (r.error || '').split('\n')[0];
      }
    } else if (S.view && !S.job) {
      state = 'done'; label = 'RESULT'; num.textContent = `+${R.genCount.toLocaleString()}`; unit.textContent = 'notes';
      phase = '已恢复上次结果。'; detail = '可直接下载或框选局部重写'; bar.style.width = '100%';
    } else if (S.source) {
      state = 'idle'; label = 'READY';
      const gaps = plannedGaps(), total = gaps.reduce((s, [a, b]) => s + b - a, 0);
      num.textContent = pad(gaps.length); unit.textContent = '段待写';
      phase = gaps.length ? `共 ${fmtSec(total)} 待写${S.gapMode === 'auto' ? '（预估）' : ''}` : (S.gapMode === 'manual' ? '请先添加待写区间。' : '未检测到空段，可调低阈值或手动指定。');
      detail = currentCheckpoint() ? (ckDisplay(currentCheckpoint()) || `${currentCheckpoint().source || ''} · step ${currentCheckpoint().step ?? '—'}`) : '请选择模型检查点';
      bar.style.width = '0%';
    } else { num.textContent = '—'; unit.textContent = ''; bar.style.width = '0%'; }

    run.dataset.state = state; $('runState').textContent = label; $('runPhase').textContent = phase; $('runDetail').textContent = detail;
    const evaluation = S.health.training?.evaluation;
    const canContinue = !!(S.lastRun?.status === 'cancelled' && S.view?.filled_path && !S.job && currentCheckpoint() && !isBusy() && S.connected && !evaluation);
    const contBtn = $('continueBtn');
    contBtn.hidden = !canContinue;
    contBtn.disabled = !canContinue;
    const runBtn = $('runBtn');
    runBtn.disabled = !S.source || !currentCheckpoint() || isBusy() || !S.connected || evaluation || S.loadingSource
      || (S.gapMode === 'manual' && !S.manualGaps.length);
    runBtn.className = 'cta';
    runBtn.querySelector('span').textContent = canContinue ? '重试' : (S.view && !S.view.live ? '重新补全整张' : '补全谱面');
    const kbd = runBtn.querySelector('kbd');
    if (kbd) kbd.hidden = canContinue;
    const stop = $('stopBtn');
    stop.hidden = !S.job || !['queued', 'running', 'cancelling'].includes(S.job.status);
    stop.disabled = S.job?.status === 'cancelling';
    stop.textContent = S.job?.status === 'cancelling' ? '停止中…' : '停止';
    const unloadBtn = $('unloadBtn');
    if (unloadBtn) {
      const loaded = S.health?.model_loaded === true;
      unloadBtn.disabled = isBusy() || !!S.unloading || !S.connected || !loaded;
      unloadBtn.textContent = S.unloading ? '卸载中…' : '卸载模型';
    }
    renderResult(); renderRefine(); renderVersions(); renderChip(); renderHero();
  }
  setInterval(() => {
    if (S.job && S.jobStarted) $('runTime').textContent = fmtElapsed(Date.now() / 1000 - S.jobStarted);
    else if (!S.job) $('runTime').textContent = S.lastRun?.elapsed ? fmtElapsed(S.lastRun.elapsed) : '—';
  }, 1000);

  function renderResult() {
    const v = S.view, card = $('resultCard');
    card.hidden = !(v && !v.live && v.downloads?.osu);
    if (card.hidden) return;
    $('resultMeta').textContent = v.seed != null ? `seed ${v.seed}` : '已完成';
    const box = $('downloads'); box.replaceChildren();
    for (const [kind, label, sub] of [['osz', '.osz', 'osu! 谱包'], ['mcz', '.mcz', 'Malody 谱包'], ['osu', '.osu', '单文件']]) {
      if (!v.downloads[kind]) continue;
      const a = document.createElement('a'); a.href = v.downloads[kind]; a.download = '';
      a.innerHTML = `<b>${label}</b><small>${sub} ↓</small>`; box.append(a);
    }
  }

  function findRetryCandidate() {
    if (!S.view) return null;
    const hist = S.view.refinement_history || [];
    const cur = hist.find((h) => h.job_id === S.view.job_id);
    if (cur && cur.parent_job_id && cur.regions?.length) {
      return { parentJobId: cur.parent_job_id, regions: cur.regions };
    }
    if (S.lastRefined?.regions?.length) return S.lastRefined;
    const lastWithRegions = [...hist].reverse().find((h) => h.parent_job_id && h.regions?.length);
    return lastWithRegions ? { parentJobId: lastWithRegions.parent_job_id, regions: lastWithRegions.regions } : null;
  }

  function renderRefine() {
    const card = $('refineCard'), show = canRefine();
    card.hidden = !show;
    if (!show) return;
    const list = $('selList'); list.replaceChildren();
    S.selections.forEach(([a, b], i) => {
      const li = document.createElement('li'); li.className = 'sel-item';
      li.innerHTML = `
        <div class="sel-row-top">
          <i class="sel-dot"></i>
          <div class="sel-edit">
            <input aria-label="起点" value="${fmtClock(a)}">
            <span>→</span>
            <input aria-label="终点" value="${fmtClock(b)}">
          </div>
          <span class="sel-len">${fmtSec(b - a)}</span>
          <button type="button" class="x-btn" aria-label="删除选区">×</button>
        </div>
        <div class="sel-row-tools">
          <button type="button" class="mini-chip" data-jump="start">跳至起点</button>
          <button type="button" class="mini-chip" data-jump="end">跳至终点</button>
        </div>`;
      const [ia, ib] = li.querySelectorAll('input');
      const commit = () => {
        const na = parseClock(ia.value), nb = parseClock(ib.value);
        if (!Number.isFinite(na) || !Number.isFinite(nb) || nb <= na) { toast('时间格式应为 m:ss.mmm，且终点晚于起点', 'error'); renderRefine(); return; }
        const merged = S.selections.filter((_, j) => j !== i); merged.push([na, nb]);
        S.selections = mergeRanges(merged); onRegionsChanged();
      };
      ia.addEventListener('change', commit); ib.addEventListener('change', commit);
      li.querySelector('[data-jump="start"]').onclick = () => seek(a - S.windowMs * 0.12);
      li.querySelector('[data-jump="end"]').onclick = () => seek(b - S.windowMs * 0.45);
      li.querySelector('.x-btn').onclick = () => { S.selections.splice(i, 1); onRegionsChanged(); };
      list.append(li);
    });
    $('selSummary').textContent = `${S.selections.length} 个区域`;
    $('refineBtn').disabled = !S.selections.length || !S.connected;
    $('clearSelBtn').disabled = !S.selections.length;
    const retry = findRetryCandidate();
    $('retryLastBtn').hidden = !retry;
  }

  function renderVersions() {
    const hist = S.view?.refinement_history || [];
    const card = $('versionsCard');
    card.hidden = hist.length < 2;
    if (card.hidden) return;
    $('versionsMeta').textContent = `${hist.length} 个版本`;
    const list = $('versionList'); list.replaceChildren();
    hist.forEach((v, i) => {
      const li = document.createElement('li');
      li.className = (v.job_id === S.view.job_id ? 'current ' : '') + (v.available ? '' : 'unavailable');
      const what = i === 0 ? '首次补全' : `局部重写 · ${v.regions?.length || 0} 个区域`;
      const sub = [v.seed != null && `seed ${v.seed}`, !v.available && v.status].filter(Boolean).join(' · ');
      li.innerHTML = `<span class="v-no">v${i + 1}</span><span class="v-copy"><b>${escapeHtml(what)}</b><small>${escapeHtml(sub)}</small></span>`;
      if (i > 0 && v.regions?.length) {
        const actions = document.createElement('span'); actions.className = 'v-actions';
        const loadBtn = document.createElement('button'); loadBtn.type = 'button'; loadBtn.className = 'v-btn'; loadBtn.textContent = '载入选区';
        loadBtn.onclick = (e) => {
          e.stopPropagation();
          if (!canRefine()) return;
          S.selections = mergeRanges(v.regions);
          onRegionsChanged();
          seek(S.selections[0][0] - S.windowMs * 0.15);
          toast('已载入选区，可在左侧拖动红线微调');
        };
        const retryBtn = document.createElement('button'); retryBtn.type = 'button'; retryBtn.className = 'v-btn retry'; retryBtn.textContent = '重试';
        retryBtn.title = '对同一选区重新生成一版';
        retryBtn.onclick = (e) => { e.stopPropagation(); void retryRegion(v.parent_job_id || S.view.job_id, v.regions); };
        actions.append(loadBtn, retryBtn);
        li.append(actions);
      }
      if (v.available && v.job_id !== S.view.job_id) li.onclick = () => openVersion(v.job_id);
      list.append(li);
    });
  }

  // ─── source loading ───────────────────────────────────────
  async function uploadFile(file) {
    if (!file) return;
    if (S.job) { toast('正在生成中，完成或停止后再更换谱面', 'error'); return; }
    if (!/\.(osu|osz|mcz|zip)$/i.test(file.name)) { toast('只支持 .osu / .osz / .mcz / .zip 文件', 'error'); return; }
    const drop = $('drop'); drop.classList.add('loading'); S.loadingSource = true;
    $('dropTitle').textContent = `正在载入 ${file.name}…`;
    try {
      const form = new FormData(); form.append('file', file);
      const up = await api('/api/upload', { method: 'POST', body: form, timeout: 180000 });
      await loadSourcePath(up.osu_path, { audio: up.audio_path, name: file.name, fallback: up });
    } catch (e) { toast(e.message, 'error'); }
    finally { drop.classList.remove('loading'); S.loadingSource = false; renderHero(); renderRun(); if (!S.source) $('dropTitle').textContent = '拖入 .osu · .osz · .mcz'; }
  }
  async function loadSourcePath(path, { audio, name, quiet = false, keepView = false, fallback = null } = {}) {
    let info;
    try {
      info = await api('/api/inspect', { method: 'POST', json: { beatmap_path: path, audio_path: audio || '' }, timeout: 120000 });
    } catch (e) {
      if (e.status === 404 && fallback) {
        info = { osu_path: fallback.osu_path, audio_path: fallback.audio_path, audio_url: null, notes: [], timing_points: [], metadata: {}, duration: fallback.duration };
      } else { if (!quiet) toast(e.message, 'error'); return false; }
    }
    S.source = { path, osuPath: info.osu_path, audioPath: info.audio_path || audio || null, audioUrl: info.audio_url, name: name || basename(info.osu_path),
      notes: info.notes || [], timing: info.timing_points || [], meta: info.metadata || {}, duration: info.duration || 0 };
    if (!keepView) {
      S.view = null; S.selections = []; S.lastRun = null; S.lastRefined = null; S.audioDur = 0;
      const draft = LS.get('draft', {});
      if (samePath(draft.path, S.source.osuPath) && draft.gapMode === 'manual') { S.manualGaps = draft.manualGaps || []; setGapMode('manual', { silent: true }); }
      else { S.manualGaps = []; setGapMode('auto', { silent: true }); }
      S.cursor = (S.source.notes[0]?.t ?? 0) - S.windowMs * 0.3;
      setAudio(currentAudioUrl());
      if (!quiet) toast(`已载入 ${S.source.notes.length.toLocaleString()} 个物件`, 'ok');
    }
    rebuild(); renderGaps(); renderRun(); saveDraft();
    return true;
  }

  // ─── unified single-flight sync & job lifecycle (no SSE) ──
  // One sequential loop handles both active job progress and idle health checks,
  // avoiding persistent SSE sockets and browser connection-pool exhaustion.
  let syncTimer = 0, syncInFlight = false, syncFails = 0;
  let syncAbort = new AbortController();
  function previewToView(preview, extra) {
    return { ...(S.view || {}), ...(preview || {}), filled_notes: preview?.filled_notes || S.view?.filled_notes || S.source?.notes || [], ...extra };
  }
  function scheduleSync(ms) {
    clearTimeout(syncTimer);
    syncTimer = setTimeout(() => { void syncStep(); }, ms);
  }
  function track(jobId, status = 'queued') {
    S.job = { id: jobId, status }; S.progress = { phase: status }; S.maxPct = 0; S.previewVersion = -1; S.eventSeq = -1; S.lastRun = null;
    S.jobStarted = Date.now() / 1000;
    syncFails = 0;
    saveSession();
    renderRun(); requestDraw();
    scheduleSync(80);
  }
  async function syncStep() {
    if (syncInFlight) return;
    if (!S.job && document.hidden) { scheduleSync(5000); return; }
    syncInFlight = true;
    try {
      if (S.job) {
        const jobId = S.job.id;
        const seq = Number.isFinite(S.eventSeq) ? S.eventSeq : -1;
        const st = await api(`/api/status/${encodeURIComponent(jobId)}?preview_version=${S.previewVersion}&since_seq=${seq}&compact=1`, {
          timeout: 15000, retries: 1, signal: syncAbort.signal,
        });
        if (S.job?.id !== jobId) return;
        syncFails = 0; S.connected = true;
        if (st.started) S.jobStarted = st.started;
        const v = Number(st.preview_version);
        if (st.preview && Number.isFinite(v) && (v > S.previewVersion || !S.view)) {
          applyPreview(st.preview); S.previewVersion = v;
        } else if (Array.isArray(st.preview_delta) && st.preview_delta.length && S.view) {
          applyPreviewDelta(st.preview_delta);
          if (Number.isFinite(v)) S.previewVersion = v;
        } else if (Number.isFinite(v)) {
          S.previewVersion = v;
        }
        if (Number.isFinite(Number(st.event_seq))) S.eventSeq = Number(st.event_seq);
        applyProgress(st.status, st.progress);
        if (TERMINAL.has(st.status)) {
          syncInFlight = false;
          await finish(jobId, st);
          scheduleSync(15000);
          return;
        }
      } else {
        const h = await api('/api/health', { timeout: 15000, retries: 1, signal: syncAbort.signal });
        S.health = h; S.connected = true; syncFails = 0;
        renderChip(); renderRun();
        if (h.inference_busy && !S.job && !S.submitting) {
          await adoptActiveJob();
        }
      }
    } catch (e) {
      if (e.name === 'AbortError') return;
      if (S.job && e.status === 404) {
        S.job = null; syncFails = 0; saveSession();
        toast('服务已重置，请重新提交', 'error'); renderRun();
      } else {
        syncFails++;
        if (syncFails >= 4) { S.connected = false; renderChip(); renderRun(); }
      }
    } finally {
      syncInFlight = false;
    }
    const nextMs = S.job
      ? (syncFails ? Math.min(3500, 900 * syncFails) : 100)
      : (syncFails ? Math.min(12000, 3000 * syncFails) : 15000);
    scheduleSync(nextMs);
  }
  function applyProgress(status, progress) {
    if (!S.job) return;
    if (status) S.job.status = status;
    if (progress) S.progress = progress;
    if (S.view) S.view.active_chunk = progress?.active_chunk ?? S.view.active_chunk;
    renderRun(); requestDraw();
  }
  function applyPreview(preview) {
    S.view = previewToView(preview, { job_id: S.job?.id || S.view?.job_id, live: true });
    rebuild(); renderHero();
  }
  function applyPreviewDelta(delta) {
    if (!S.view || !delta.length) return;
    const byKey = new Map();
    for (const n of (S.view.filled_notes || [])) byKey.set(`${n.t}:${n.c}`, n);
    for (const n of delta) byKey.set(`${n.t}:${n.c}`, n);
    const merged = Array.from(byKey.values()).sort((a, b) => a.t - b.t || a.c - b.c);
    S.view = { ...S.view, filled_notes: merged, live: true };
    rebuild();
    $('statNotes').innerHTML = `${R.notes.length.toLocaleString()}${R.genCount ? ` <small>+${R.genCount.toLocaleString()}</small>` : ''}`;
  }
  async function finish(jobId, st) {
    clearTimeout(syncTimer);
    const elapsed = st.started && st.finished ? st.finished - st.started : (S.jobStarted ? Date.now() / 1000 - S.jobStarted : null);
    const status = st.status;
    let result = null;
    if (status === 'done' || status === 'done_empty' || status === 'cancelled') {
      for (let i = 0; i < 4 && !result; i++) {
        try { const r = await api(`/api/result/${encodeURIComponent(jobId)}`, { retries: 2 }); if (r.status === 'ok') result = r; else break; }
        catch { await sleep(500 * (i + 1)); }
      }
    }
    if (S.job?.id !== jobId) return;
    S.job = null; S.progress = {}; S.maxPct = 0;
    S.lastRun = { status, error: st.error, elapsed };
    if (result) setView(result);
    else if (S.view) S.view = { ...S.view, live: false, active_chunk: null, source_sha256: null };
    if (status === 'done' || status === 'done_empty' || status === 'cancelled') {
      S.health = { ...S.health, model_loaded: true };
    }
    if (status === 'done') toast(`完成 · 共写入 ${R.genCount.toLocaleString()} 个物件`, 'ok');
    else if (status === 'done_empty') toast('没有需要补写的空段');
    else if (status === 'cancelled') toast('已停止生成，可继续生成或直接选区微调');
    else if (status === 'error') toast(`生成出错：${(st.error || '').split('\n')[0] || '请重试'}`, 'error');
    saveSession();
    rebuild(); renderRun();
  }
  function setView(result, { rootPath } = {}) {
    S.view = {
      job_id: result.job_id, filled_path: result.filled_path, orig_notes: result.orig_notes, filled_notes: result.filled_notes, holes: result.holes || [],
      timing_points: result.timing_points, duration: result.duration, title: result.title, seed: result.seed,
      source_sha256: result.source_sha256, refinement_history: result.refinement_history || [], parent_job_id: result.parent_job_id,
      downloads: { osu: result.download_url, osz: result.osz_url, mcz: result.mcz_url },
      live: false, active_chunk: null, rootPath: rootPath ?? S.view?.rootPath ?? S.source?.osuPath, audioPath: S.view?.audioPath || S.source?.audioPath || '',
    };
    saveSession();
    setAudio(currentAudioUrl()); rebuild(); renderRun();
  }

  async function runContinue() {
    const ck = currentCheckpoint();
    if (!ck || !S.view?.filled_path || isBusy()) return;
    const pt = /\.pt$/i.test(ck.path), p11Window = pt && !/^(whole_step_|continuous_step_)/.test(ck.name || basename(ck.path));
    const fixed = $('fixedSeed').checked;
    const seedText = fixed ? $('seed').value.trim() : '';
    const resolvedAudio = S.view.audioPath || S.source?.audioPath || '';
    const body = {
      beatmap_path: S.view.filled_path,
      audio_path: resolvedAudio,
      checkpoint: ck.path,
      holes: null,
      holes_source_path: null,
      gap_threshold: Math.round(threshold() * 1000),
      extra_fill_passes: 1,
      seed: seedText === '' ? null : Number(seedText),
      auto_random_seed: !fixed || seedText === '',
      temperature: Number($('temperature').value),
      top_p: p11Window ? '' : 0.95,
      decoder_lora_scale: 1,
      precision: 'fp32',
      anchor_range_mode: 'bounded',
      reference_cache: true,
      generated_as_original: false,
      rounds: 8,
      export_osz: $('exportOsz').checked,
      export_mcz: $('exportMcz').checked,
    };
    S.submitting = true; renderRun(); audio.pause();
    try {
      const r = await api('/api/fill', { method: 'POST', json: body, timeout: 60000 });
      if (fixed && seedText === '') $('seed').value = r.seed;
      S.selections = [];
      S.view = {
        ...S.view, job_id: r.job_id, orig_notes: S.view.filled_notes, filled_notes: S.view.filled_notes,
        holes: [], live: true, active_chunk: null, seed: r.seed, source_sha256: null,
        rootPath: S.source?.osuPath || S.view.rootPath, audioPath: resolvedAudio,
      };
      setAudio(currentAudioUrl());
      if (!S.follow) setFollow(true);
      track(r.job_id); rebuild();
      toast('继续补全剩余空段');
    } catch (e) { toast(e.message, 'error'); }
    finally { S.submitting = false; renderRun(); }
  }

  async function runFill() {
    const ck = currentCheckpoint();
    if ($('runBtn').disabled || !S.source || !ck) return;
    const manual = S.gapMode === 'manual';
    const pt = /\.pt$/i.test(ck.path), p11Window = pt && !/^(whole_step_|continuous_step_)/.test(ck.name || basename(ck.path));
    const fixed = $('fixedSeed').checked;
    const seedText = fixed ? $('seed').value.trim() : '';
    const resolvedAudio = S.source.audioPath || S.view?.audioPath || '';
    const body = {
      beatmap_path: S.source.osuPath,
      audio_path: resolvedAudio,
      checkpoint: ck.path,
      holes: manual ? mergeRanges(S.manualGaps) : null,
      holes_source_path: manual ? S.source.osuPath : null,
      gap_threshold: Math.round(threshold() * 1000),
      extra_fill_passes: 1,
      seed: seedText === '' ? null : Number(seedText),
      auto_random_seed: !fixed || seedText === '',
      temperature: Number($('temperature').value),
      top_p: p11Window ? '' : 0.95,
      decoder_lora_scale: 1,
      precision: 'fp32',
      anchor_range_mode: 'bounded',
      reference_cache: true,
      generated_as_original: false,
      rounds: 8,
      export_osz: $('exportOsz').checked,
      export_mcz: $('exportMcz').checked,
    };
    S.submitting = true; renderRun(); audio.pause();
    try {
      const r = await api('/api/fill', { method: 'POST', json: body, timeout: 60000 });
      if (fixed && seedText === '') $('seed').value = r.seed;
      S.selections = []; S.lastRefined = null;
      S.view = { job_id: r.job_id, orig_notes: S.source.notes, filled_notes: S.source.notes, holes: body.holes || [],
        timing_points: S.source.timing, duration: S.source.duration, live: true, active_chunk: null, seed: r.seed, rootPath: S.source.osuPath, audioPath: resolvedAudio, refinement_history: [] };
      setAudio(currentAudioUrl());
      if (!S.follow) setFollow(true);
      track(r.job_id); rebuild();
      toast('开始补全谱面');
    } catch (e) { toast(e.message, 'error'); }
    finally { S.submitting = false; renderRun(); }
  }

  async function submitRefine(parentJobId, baseHash, regions) {
    const ck = currentCheckpoint();
    if (!ck || !regions.length) return;
    const body = {
      parent_job_id: parentJobId,
      base_source_hash: baseHash,
      regions: mergeRanges(regions),
      edit_method: 'regenerate',
      request_id: `studio-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`,
      checkpoint: ck.path,
      precision: 'fp32',
      gap_threshold: Math.round(threshold() * 1000),
      decoder_lora_scale: 1,
      temperature: Number($('temperature').value),
      top_p: 0.95,
      export_osz: $('exportOsz').checked,
      export_mcz: $('exportMcz').checked,
    };
    S.submitting = true; renderRun(); audio.pause();
    try {
      const r = await api('/api/refine', { method: 'POST', json: body, timeout: 60000 });
      S.lastRefined = { parentJobId, regions: body.regions };
      S.view = { ...S.view, job_id: r.job_id, parent_job_id: parentJobId, source_sha256: null, live: true, active_chunk: null, seed: r.seed, holes: body.regions };
      S.selections = [];
      setAudio(currentAudioUrl());
      seek(body.regions[0][0] - S.windowMs * 0.2, { stopFollow: false });
      track(r.job_id); rebuild();
      toast(`开始重写 ${body.regions.length} 个区域`);
    } catch (e) { toast(e.message, 'error'); }
    finally { S.submitting = false; renderRun(); }
  }

  async function runRefine() {
    if (!canRefine() || !S.selections.length) return;
    await submitRefine(S.view.job_id, S.view.source_sha256, S.selections);
  }

  async function retryRegion(parentJobId, regions) {
    if (isBusy() || !regions?.length) return;
    let baseHash = null;
    if (S.view?.job_id === parentJobId && S.view.source_sha256) {
      baseHash = S.view.source_sha256;
    } else {
      try {
        const parentResult = await api(`/api/result/${encodeURIComponent(parentJobId)}`);
        if (parentResult.status !== 'ok' || !parentResult.source_sha256) throw new Error('原版本不可用');
        baseHash = parentResult.source_sha256;
      } catch (e) { toast(`无法重试：${e.message}`, 'error'); return; }
    }
    await submitRefine(parentJobId, baseHash, regions);
  }

  async function unloadModel() {
    if (isBusy() || S.unloading) return;
    S.unloading = true; renderRun();
    try {
      const r = await api('/api/model/unload', { method: 'POST', json: {}, timeout: 30000 });
      S.health = { ...S.health, model_loaded: !!r.model_loaded };
      toast(r.message || '模型已卸载', r.unloaded ? 'ok' : 'info');
    } catch (e) {
      toast(`卸载失败：${e.message}`, 'error');
    } finally {
      S.unloading = false; renderRun();
    }
  }
  async function stopJob() {
    if (!S.job) return;
    $('stopBtn').disabled = true;
    try { const r = await api(`/api/cancel/${encodeURIComponent(S.job.id)}`, { method: 'POST' }); applyProgress(r.status === 'cancelling' ? 'cancelling' : S.job.status); }
    catch (e) { toast(e.message, 'error'); $('stopBtn').disabled = false; }
  }
  async function openVersion(jobId) {
    if (isBusy()) return;
    try { const r = await api(`/api/result/${encodeURIComponent(jobId)}`); if (r.status !== 'ok') throw new Error('该版本不可用'); S.selections = []; S.lastRun = null; setView(r); toast('已切换版本'); }
    catch (e) { toast(e.message, 'error'); }
  }

  // ─── F5 session restore & active job adoption ─────────────
  async function adoptActiveJob() {
    try {
      const ws = await api(`/api/workspace?client_id=${deviceId}`, { retries: 1, signal: syncAbort.signal });
      const job = ws.job;
      if (job && ACTIVE.has(job.status) && !S.job) {
        const params = job.params || {};
        const rootPath = params.pattern_origin || params.beatmap_path;
        const rootAudio = params.resolved_audio_path || params.audio_path || '';
        S.view = previewToView(job.preview, { job_id: job.job_id, live: true, rootPath, audioPath: rootAudio, seed: params.seed });
        track(job.job_id, job.status); setAudio(currentAudioUrl()); rebuild();
        if (rootPath && (!samePath(rootPath, S.source?.osuPath) || !S.source?.audioPath)) {
          void loadSourcePath(rootPath, { audio: rootAudio, quiet: true, keepView: true });
        }
      }
    } catch { /* retry on next sync tick */ }
  }
  async function restoreSession() {
    const sess = LS.get('session', null);
    let wsJob = null;
    try {
      const ws = await api(`/api/workspace?client_id=${deviceId}`, { timeout: 15000, retries: 2 });
      wsJob = ws.job || null;
      S.connected = true;
    } catch { /* fall back to local session */ }

    // 1. Prefer an active job on the server; otherwise check saved session.jobId.
    let targetJob = (wsJob && ACTIVE.has(wsJob.status)) ? wsJob : null;
    if (!targetJob && sess?.jobId && sess.jobId !== wsJob?.job_id) {
      try {
        const st = await api(`/api/status/${encodeURIComponent(sess.jobId)}`, { timeout: 12000, retries: 1 });
        if (ACTIVE.has(st.status)) {
          targetJob = { job_id: sess.jobId, status: st.status, params: st.params || {}, preview: st.preview };
        } else if (st.status === 'done' || st.status === 'done_empty' || st.status === 'cancelled') {
          const r = await api(`/api/result/${encodeURIComponent(sess.jobId)}`, { timeout: 12000, retries: 1 }).catch(() => null);
          if (r?.status === 'ok') targetJob = { job_id: sess.jobId, status: st.status, params: st.params || {}, result: r };
        }
      } catch { /* ignore stale job id */ }
    }
    if (!targetJob && wsJob && wsJob.result?.status === 'ok') targetJob = wsJob;

    if (targetJob) {
      const params = targetJob.params || {};
      const rootPath = params.pattern_origin || params.beatmap_path || sess?.rootPath || sess?.source?.osuPath;
      const rootAudio = params.resolved_audio_path || params.audio_path || sess?.audioPath || sess?.source?.audioPath || '';
      if (ACTIVE.has(targetJob.status)) {
        S.view = previewToView(targetJob.preview, { job_id: targetJob.job_id, live: true, rootPath, audioPath: rootAudio, seed: params.seed });
        track(targetJob.job_id, targetJob.status);
      } else if (targetJob.result?.status === 'ok') {
        if (targetJob.status === 'cancelled') S.lastRun = { status: 'cancelled', error: null, elapsed: null };
        setView(targetJob.result, { rootPath });
        if (S.view && rootAudio) S.view.audioPath = rootAudio;
        if (sess && sess.jobId === targetJob.job_id) {
          if (Array.isArray(sess.selections)) S.selections = mergeRanges(sess.selections);
          if (sess.lastRefined) S.lastRefined = sess.lastRefined;
        }
      }
      setAudio(currentAudioUrl()); rebuild();
      if (rootPath) await loadSourcePath(rootPath, { audio: rootAudio, name: sess?.source?.name, quiet: true, keepView: true });
      const notes = S.view?.filled_notes || [];
      S.cursor = (sess && sess.jobId === targetJob.job_id && Number.isFinite(sess.cursor))
        ? sess.cursor
        : (R.holes[0]?.[0] ?? notes[0]?.t ?? 0) - S.windowMs * 0.3;
      renderRun();
      return;
    }

    // 2. No job yet — restore uploaded source chart & draft gaps so F5 keeps everything.
    if (sess?.source?.osuPath) {
      const ok = await loadSourcePath(sess.source.osuPath, { audio: sess.source.audioPath, name: sess.source.name, quiet: true });
      if (ok) {
        if (sess.gapMode === 'manual' && Array.isArray(sess.manualGaps)) {
          S.manualGaps = mergeRanges(sess.manualGaps);
          setGapMode('manual', { silent: true });
        }
        if (Number.isFinite(sess.cursor)) S.cursor = sess.cursor;
        rebuild(); renderGaps(); renderRun();
      }
    }
  }

  // ─── wiring ───────────────────────────────────────────────
  function bind() {
    const fileInput = $('fileInput');
    fileInput.addEventListener('change', () => { uploadFile(fileInput.files[0]); fileInput.value = ''; });
    $('drop').addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); } });

    let dragDepth = 0;
    const extractDroppedFile = (dt) => {
      if (!dt) return null;
      if (dt.files && dt.files.length) return dt.files[0];
      if (dt.items && dt.items.length) {
        for (const item of Array.from(dt.items)) {
          if (item.kind === 'file' && typeof item.getAsFile === 'function') {
            const f = item.getAsFile();
            if (f) return f;
          }
        }
      }
      return null;
    };
    const clearDrag = () => { dragDepth = 0; document.body.classList.remove('dragging'); $('drop').classList.remove('over'); };
    window.addEventListener('dragenter', (e) => {
      e.preventDefault();
      dragDepth++;
      document.body.classList.add('dragging');
      $('drop').classList.add('over');
    }, true);
    window.addEventListener('dragover', (e) => {
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    }, true);
    window.addEventListener('dragleave', (e) => {
      if (!e.relatedTarget || --dragDepth <= 0) clearDrag();
    }, true);
    window.addEventListener('dragend', clearDrag, true);
    window.addEventListener('blur', clearDrag);
    window.addEventListener('drop', (e) => {
      e.preventDefault();
      e.stopPropagation();
      clearDrag();
      const file = extractDroppedFile(e.dataTransfer);
      if (file) void uploadFile(file);
    }, true);

    $('playBtn').onclick = togglePlay;
    $('zoomIn').onclick = () => zoom(1 / 1.25);
    $('zoomOut').onclick = () => zoom(1.25);
    $('division').onchange = (e) => { S.division = e.target.value; saveSettings(); requestDraw(); };
    $('follow').onchange = (e) => setFollow(e.target.checked);
    $('hitsoundBtn').onclick = () => setHitsound(!S.hitsound);
    $('hitsoundVol').addEventListener('input', (e) => setHitsoundVol(e.target.value));
    $('selectModeBtn').onclick = () => {
      if (S.selectMode) {
        setSelectMode(false);
        clearEditableRegions();
      } else {
        setSelectMode(true);
      }
    };

    document.querySelectorAll('[data-gap-mode]').forEach((b) => (b.onclick = () => setGapMode(b.dataset.gapMode)));
    $('gapThreshold').addEventListener('input', () => { saveSettings(); if (S.gapMode === 'auto') onRegionsChanged(); });
    $('addGapBtn').onclick = () => { if (!S.source) return; const a = Math.max(0, Math.round(S.cursor)); S.manualGaps = mergeRanges([...S.manualGaps, [a, Math.min(R.duration, a + 8000)]]); onRegionsChanged(); };
    $('copyAutoBtn').onclick = () => { S.manualGaps = mergeRanges([...S.manualGaps, ...estimateGaps()]); onRegionsChanged(); };
    $('clearGapsBtn').onclick = () => { S.manualGaps = []; onRegionsChanged(); };

    $('checkpoint').onchange = () => { saveSettings(); renderModel(); };
    $('unloadBtn').onclick = unloadModel;
    $('rescanBtn').onclick = () => loadCheckpoints({ quiet: false });
    $('temperature').addEventListener('input', () => { syncSliders(); saveSettings(); });
    $('fixedSeed').onchange = () => { $('seedRow').hidden = !$('fixedSeed').checked; saveSettings(); };
    $('diceBtn').onclick = () => { $('seed').value = Math.floor(Math.random() * 2e9); };
    $('resetOptions').onclick = () => {
      $('temperature').value = 1; $('fixedSeed').checked = false; $('seedRow').hidden = true; $('seed').value = '';
      $('exportOsz').checked = true; $('exportMcz').checked = true;
      syncSliders(); saveSettings();
    };
    ['exportOsz', 'exportMcz'].forEach((id) => $(id).addEventListener('change', saveSettings));

    $('continueBtn').onclick = runContinue;
    $('runBtn').onclick = runFill;
    $('stopBtn').onclick = stopJob;
    $('refineBtn').onclick = runRefine;
    $('clearSelBtn').onclick = () => { S.selections = []; onRegionsChanged(); };
    $('retryLastBtn').onclick = () => {
      const c = findRetryCandidate();
      if (c) void retryRegion(c.parentJobId, c.regions);
    };

    // Modals (Tutorial & Shortcuts)
    const guideModal = $('guideModal'), keysModal = $('keysModal');
    $('guideBtn').onclick = () => { guideModal.hidden = false; };
    $('guideClose').onclick = $('guideOk').onclick = () => { guideModal.hidden = true; };
    guideModal.addEventListener('click', (e) => { if (e.target === guideModal) guideModal.hidden = true; });
    $('keysBtn').onclick = () => { keysModal.hidden = false; };
    $('keysClose').onclick = $('keysOk').onclick = () => { keysModal.hidden = true; };
    keysModal.addEventListener('click', (e) => { if (e.target === keysModal) keysModal.hidden = true; });

    document.addEventListener('keydown', (e) => {
      const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName);
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); runFill(); return; }
      if (e.key === 'Escape') {
        if (!guideModal.hidden) guideModal.hidden = true;
        else if (!keysModal.hidden) keysModal.hidden = true;
        else if (S.selectMode) setSelectMode(false);
        else if (S.selections.length && !typing) { S.selections = []; onRegionsChanged(); }
        return;
      }
      if (typing || e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.key === ' ') { e.preventDefault(); togglePlay(); }
      else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); seek(S.cursor + (e.key === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? 5000 : 1000)); }
      else if (e.key === '+' || e.key === '=') zoom(1 / 1.25);
      else if (e.key === '-' || e.key === '_') zoom(1.25);
      else if (e.key === 'f' || e.key === 'F') setFollow(!S.follow);
      else if (e.key === 'h' || e.key === 'H') setHitsound(!S.hitsound);
      else if (e.key === '?') keysModal.hidden = false;
    });

    const ro = new ResizeObserver(() => { sizeCanvas(pf); if (!$('strip').hidden) sizeCanvas(ov); requestDraw(); });
    ro.observe(pf.canvas); ro.observe(ov.canvas);
    window.addEventListener('resize', () => { sizeCanvas(pf); sizeCanvas(ov); requestDraw(); });
    window.addEventListener('pagehide', () => { saveSession(); syncAbort.abort(); });
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden) scheduleSync(150);
      else saveSession();
    });
  }

  async function init() {
    applySettings(); bind(); sizeCanvas(pf); renderGaps(); renderRun();
    requestDraw();
    // Sequential startup avoids opening a burst of sockets on F5.
    await loadCheckpoints();
    await restoreSession();
    sizeCanvas(ov); requestDraw();
    scheduleSync(S.job ? 400 : 12000);
  }
  init();
})();

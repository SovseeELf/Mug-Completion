(() => {
  "use strict";

  const positiveModulo = (value, divisor) => ((value % divisor) + divisor) % divisor;

  function getGridLines(timingPoints, startMs, endMs, division) {
    const subdivisions = Number(division);
    if (![1, 2, 4, 8].includes(subdivisions) || !Array.isArray(timingPoints)
        || endMs < startMs) return [];
    const points = timingPoints.map((p) => ({offset: Number(p.offset_ms),
      beatLength: Number(p.beat_length_ms), meter: Math.trunc(Number(p.meter))}))
      .filter((p) => Number.isFinite(p.offset) && p.beatLength > 0 && Number.isFinite(p.beatLength) && p.meter > 0)
      .sort((a, b) => a.offset - b.offset);
    const lines = [];
    for (let i = 0; i < points.length; i++) {
      const p = points[i], next = points[i + 1]?.offset;
      const lower = Math.max(startMs, i === 0 ? startMs : p.offset);
      const upper = Math.min(endMs, next ?? endMs), step = p.beatLength / subdivisions;
      const first = Math.ceil((lower - p.offset) / step - 1e-9);
      const last = Math.floor((upper - p.offset) / step + 1e-9);
      // Bound malformed/unreasonably zoomed input without a browser freeze.
      if (last - first > 20000) continue;
      for (let k = first; k <= last; k++) {
        const timeMs = p.offset + k * step;
        if (next !== undefined && timeMs >= next - 1e-7) continue;
        const beatIndex = Math.floor(k / subdivisions), subdivisionIndex = positiveModulo(k, subdivisions);
        const isBeat = subdivisionIndex === 0;
        let effectiveDivision = subdivisions;
        let numerator = subdivisionIndex;
        while (effectiveDivision > 1 && numerator % 2 === 0) { effectiveDivision /= 2; numerator /= 2; }
        lines.push({timeMs, beatIndex, measureIndex: Math.floor(beatIndex / p.meter),
          subdivisionIndex, effectiveDivision, stepMs:step, isBeat,
          isMeasure: isBeat && positiveModulo(beatIndex, p.meter) === 0});
      }
    }
    return lines;
  }

  function nearestGridLine(timingPoints, timeMs, division, minTime = -Infinity, maxTime = Infinity) {
    const points = (timingPoints || []).filter((p) => Number(p.beat_length_ms) > 0);
    const span = Math.max(1000, ...points.map((p) => Number(p.beat_length_ms)));
    const lines = getGridLines(points, timeMs - span, timeMs + span, division);
    return lines.reduce((best, line) => {
      if (line.timeMs < minTime || line.timeMs > maxTime) return best;
      return !best || Math.abs(line.timeMs - timeMs) < Math.abs(best.timeMs - timeMs) ? line : best;
    }, null);
  }

  function lineStyle(line) {
    if (line.isMeasure) return {color:'#d7e8f1',width:1.6};
    if (line.isBeat) return {color:'#9db2be',width:1.1};
    if (line.effectiveDivision === 2) return {color:'#46b4d1',width:1.0};
    if (line.effectiveDivision === 4) return {color:'#b86cbb',width:.9};
    return {color:'#717981',width:.7};
  }

  function draw(ctx, timingPoints, startMs, endMs, yFor, xStart, xEnd, subdivisionsPerBeat) {
    const lines=getGridLines(timingPoints,startMs,endMs,subdivisionsPerBeat);
    ctx.save();ctx.beginPath();
    ctx.rect(xStart,Math.min(yFor(startMs),yFor(endMs)),xEnd-xStart,Math.abs(yFor(endMs)-yFor(startMs)));
    ctx.clip();
    for(const line of lines) {
      if(!line.isBeat && Math.abs(yFor(line.timeMs+line.stepMs)-yFor(line.timeMs))<1.5)continue;
      const style=lineStyle(line);ctx.strokeStyle=style.color;ctx.lineWidth=style.width;
      const y=yFor(line.timeMs);ctx.beginPath();ctx.moveTo(xStart,y);ctx.lineTo(xEnd,y);ctx.stroke();
    }
    ctx.restore();
  }

  globalThis.FIMBeatGrid = { draw, getGridLines, nearestGridLine, lineStyle };
})();

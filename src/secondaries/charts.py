"""Inline SVG charts for the report: lines, grouped bars and dot plots.

Each chart is an HTML <figure> with the SVG, a legend when there are two or
more series, a hover and keyboard readout, and a table with every value (the
'Show the numbers' panel), so no value depends on hovering. Colors come from
CSS variables defined in report.py, in a fixed order: series 1 is always
--s1, series 2 --s2, and so on, in light and dark mode alike.

Marks follow one spec: 2px lines, 8px markers with a 2px ring in the surface
color, bars at most 24px wide with a 4px rounded end and a square base,
hairline solid gridlines, and dashed 1.5px reference lines that carry their
name and value.
"""

from __future__ import annotations

import html
import json
import math

import numpy as np

WIDTH = 720
HEIGHT = 300
MARGIN = {"top": 16, "right": 132, "bottom": 40, "left": 56}


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def nice_step(span: float, target: int = 5) -> float:
    raw = span / max(target, 1)
    if raw <= 0 or not math.isfinite(raw):
        return 1.0
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    """Round tick values covering [lo, hi]."""
    if hi == lo:
        hi, lo = hi + 1, lo - 1
    step = nice_step(hi - lo, target)
    start = math.floor(lo / step) * step
    ticks = []
    v = start
    while v <= hi + step * 0.5 and len(ticks) < 40:
        ticks.append(round(v, 10))
        v += step
    if ticks[-1] < hi:
        ticks.append(round(ticks[-1] + step, 10))
    return ticks


class Scale:
    def __init__(self, d0: float, d1: float, r0: float, r1: float):
        self.d0, self.d1, self.r0, self.r1 = d0, d1, r0, r1

    def __call__(self, v: float) -> float:
        if self.d1 == self.d0:
            return (self.r0 + self.r1) / 2
        return self.r0 + (v - self.d0) * (self.r1 - self.r0) / (self.d1 - self.d0)


def _legend(series) -> str:
    if len(series) < 2:
        return ""
    items = []
    for s in series:
        slot = s.get("slot", 1)
        if s.get("kind") == "bar":
            key = f'<svg width="12" height="12" aria-hidden="true"><rect x="0" y="0" width="12" height="12" rx="3" fill="var(--s{slot})"/></svg>'
        elif s.get("kind") == "dot":
            fill = "var(--surface)" if s.get("hollow") else f"var(--s{slot})"
            key = (f'<svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4.5" fill="{fill}" '
                   f'stroke="var(--s{slot})" stroke-width="2"/></svg>')
        else:
            dash = ' stroke-dasharray="4 3"' if s.get("dashed") else ""
            key = f'<svg width="18" height="12" aria-hidden="true"><line x1="1" y1="6" x2="17" y2="6" stroke="var(--s{slot})" stroke-width="2.5"{dash} stroke-linecap="round"/></svg>'
        items.append(f'<span class="key">{key}{esc(s["name"])}</span>')
    return f'<div class="legend">{"".join(items)}</div>'


def _table(x_label: str, x_values, series, fmt) -> str:
    head = "".join(f"<th>{esc(s['name'])}</th>" for s in series)
    rows = []
    for i, xv in enumerate(x_values):
        cells = []
        for s in series:
            v = s["y"][i] if i < len(s["y"]) else None
            cells.append(f"<td>{esc(fmt(v)) if v is not None and np.isfinite(v) else ''}</td>")
        rows.append(f"<tr><th scope=\"row\">{esc(xv)}</th>{''.join(cells)}</tr>")
    return (f'<details class="numbers"><summary>Show the numbers</summary><div class="scroll"><table>'
            f'<thead><tr><th>{esc(x_label)}</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></details>')


def _figure(chart_id: str, title: str, subtitle: str, svg: str, legend: str, table: str, points, note: str = "") -> str:
    # "<" is written as \u003c so that no name can open or close a tag inside the script block.
    data = json.dumps(points, separators=(",", ":")).replace("<", "\\u003c")
    note_html = f'<p class="note">{note}</p>' if note else ""
    return (f'<figure class="chart" id="{chart_id}" tabindex="0" aria-label="{esc(title)}. Use the arrow keys to read values.">'
            f'<figcaption><span class="title">{esc(title)}</span><span class="subtitle">{esc(subtitle)}</span></figcaption>'
            f'{legend}<div class="plot">{svg}<div class="tip" role="status" aria-live="polite"></div></div>{note_html}{table}'
            f'<script type="application/json" class="chart-data">{data}</script></figure>')


def _axes(xs_px, x_labels, y_ticks, y, fmt_y, width, height, m, rotate=False) -> list[str]:
    out = []
    for t in y_ticks:
        py = y(t)
        out.append(f'<line class="grid" x1="{m["left"]}" x2="{width - m["right"]}" y1="{py:.1f}" y2="{py:.1f}"/>')
        out.append(f'<text class="tick" x="{m["left"] - 8}" y="{py + 4:.1f}" text-anchor="end">{esc(fmt_y(t))}</text>')
    for px, lab in zip(xs_px, x_labels):
        if lab:
            out.append(f'<text class="tick" x="{px:.1f}" y="{height - m["bottom"] + 18}" text-anchor="middle">{esc(lab)}</text>')
    return out


def line_chart(chart_id: str, title: str, subtitle: str, x_values, x_labels, series, fmt_y, x_label: str,
               refs=(), y_min=None, y_max=None, x_numeric=None, tick_every: int = 1, end_labels: bool = True,
               note: str = "", height: int = HEIGHT, fmt_table=None) -> str:
    """Lines over shared x values. series: dicts with name, y (list), slot,
    and optional dashed, markers ('end' or 'all'). refs: horizontal ('y') or
    vertical ('x') reference lines as dicts with value and label."""
    m = dict(MARGIN)
    if not end_labels:
        m["right"] = 24
    width = WIDTH
    n = len(x_values)
    xnum = np.asarray(x_numeric if x_numeric is not None else range(n), dtype=float)
    finite = [v for s in series for v in s["y"] if v is not None and np.isfinite(v)]
    finite += [r["value"] for r in refs if r.get("axis", "y") == "y"]
    lo = min(finite) if y_min is None else y_min
    hi = max(finite) if y_max is None else y_max
    ticks = nice_ticks(lo, hi)
    y = Scale(ticks[0], ticks[-1], height - m["bottom"], m["top"])
    x = Scale(xnum.min(), xnum.max(), m["left"] + 8, width - m["right"] - 8)
    xs_px = [x(v) for v in xnum]
    last_shown = (n - 1) % tick_every == 0 or (n - 1) % tick_every >= tick_every / 2
    labels = [lab if i % tick_every == 0 or (i == n - 1 and last_shown) else "" for i, lab in enumerate(x_labels)]
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    parts += _axes(xs_px, labels, ticks, y, fmt_y, width, height, m)
    parts.append(f'<line class="axis" x1="{m["left"]}" x2="{width - m["right"]}" y1="{height - m["bottom"]:.1f}" y2="{height - m["bottom"]:.1f}"/>')
    for r in refs:
        if r.get("axis", "y") == "y":
            py = y(r["value"])
            parts.append(f'<line class="ref" x1="{m["left"]}" x2="{width - m["right"]}" y1="{py:.1f}" y2="{py:.1f}"/>')
            parts.append(f'<text class="reflabel" x="{width - m["right"] + 6}" y="{py + 4:.1f}">{esc(r["label"])}</text>')
        else:
            px = x(r["value"])
            parts.append(f'<line class="ref" x1="{px:.1f}" x2="{px:.1f}" y1="{m["top"]}" y2="{height - m["bottom"]:.1f}"/>')
            parts.append(f'<text class="reflabel" x="{px + 6:.1f}" y="{m["top"] + 10}">{esc(r["label"])}</text>')
    end_slots = []
    for s in series:
        slot = s.get("slot", 1)
        pts = [(xs_px[i], y(v)) for i, v in enumerate(s["y"]) if v is not None and np.isfinite(v)]
        if not pts:
            continue
        dash = ' stroke-dasharray="6 4"' if s.get("dashed") else ""
        if s.get("line", True):
            path = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
            parts.append(f'<path class="line" d="{path}" stroke="var(--s{slot})"{dash}/>')
        idx = [i for i, v in enumerate(s["y"]) if v is not None and np.isfinite(v)]
        marks = idx if s.get("markers") == "all" else idx[-1:]
        hollow = set(s.get("hollow_points", ()))
        for i in marks:
            px, py = xs_px[i], y(s["y"][i])
            if i in hollow:
                parts.append(f'<circle class="dot" cx="{px:.1f}" cy="{py:.1f}" r="4" fill="var(--surface)" stroke="var(--s{slot})"/>')
            else:
                parts.append(f'<circle class="dot ring" cx="{px:.1f}" cy="{py:.1f}" r="4" fill="var(--s{slot})"/>')
        if end_labels:
            end_slots.append((pts[-1][1], s["name"], s["y"][[i for i, v in enumerate(s["y"]) if v is not None and np.isfinite(v)][-1]]))
    if end_labels and end_slots:
        end_slots.sort()
        placed = []
        for py, name, v in end_slots:
            py = max(py, placed[-1] + 14) if placed else py
            placed.append(py)
            parts.append(f'<text class="endlabel" x="{width - m["right"] + 8}" y="{py + 4:.1f}">{esc(fmt_y(v))} {esc(name)}</text>')
    parts.append(f'<line class="cross" x1="0" x2="0" y1="{m["top"]}" y2="{height - m["bottom"]}" visibility="hidden"/>')
    parts.append("</svg>")
    fmt_t = fmt_table or fmt_y
    points = {"w": width, "h": height, "top": m["top"], "bottom": height - m["bottom"], "kind": "line",
              "points": [{"x": round(px, 1), "label": str(x_labels[i]),
                          "rows": [{"name": s["name"], "value": fmt_t(s["y"][i]) if i < len(s["y"]) and s["y"][i] is not None and np.isfinite(s["y"][i]) else "n/a",
                                    "slot": s.get("slot", 1), "dashed": bool(s.get("dashed"))} for s in series]}
                         for i, px in enumerate(xs_px)]}
    keys = [dict(s, kind="dot") if not s.get("line", True) else s for s in series]
    return _figure(chart_id, title, subtitle, "".join(parts), _legend(keys), _table(x_label, x_labels, series, fmt_t), points, note)


def bar_chart(chart_id: str, title: str, subtitle: str, categories, series, fmt_y, x_label: str, refs=(),
              note: str = "", height: int = HEIGHT, value_labels: bool = True, y_min=None, y_max=None) -> str:
    """Grouped vertical bars, positive or negative, from one baseline at zero.
    series: dicts with name, y (one value per category) and slot."""
    m = dict(MARGIN)
    m["right"] = 24 if not refs else 132
    width = WIDTH
    vals = [v for s in series for v in s["y"] if v is not None and np.isfinite(v)] + [0.0]
    vals += [r["value"] for r in refs]
    ticks = nice_ticks(min(vals) if y_min is None else y_min, max(vals) if y_max is None else y_max)
    y = Scale(ticks[0], ticks[-1], height - m["bottom"], m["top"])
    n, k = len(categories), len(series)
    band = (width - m["left"] - m["right"]) / max(n, 1)
    bar_w = min(24.0, (band * 0.7 - 2 * (k - 1)) / max(k, 1))
    group_w = k * bar_w + 2 * (k - 1)
    centers = [m["left"] + band * (i + 0.5) for i in range(n)]
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    parts += _axes(centers, [str(c) for c in categories], ticks, y, fmt_y, width, height, m)
    zero = y(0.0)
    for j, s in enumerate(series):
        slot = s.get("slot", j + 1)
        for i, v in enumerate(s["y"]):
            if v is None or not np.isfinite(v) or v == 0:
                continue
            x0 = centers[i] - group_w / 2 + j * (bar_w + 2)
            top, bot = (y(v), zero) if v > 0 else (zero, y(v))
            h = max(bot - top, 0.5)
            r = min(4.0, h, bar_w / 2)
            if v > 0:
                d = (f"M{x0:.1f},{bot:.1f} V{top + r:.1f} Q{x0:.1f},{top:.1f} {x0 + r:.1f},{top:.1f} H{x0 + bar_w - r:.1f} "
                     f"Q{x0 + bar_w:.1f},{top:.1f} {x0 + bar_w:.1f},{top + r:.1f} V{bot:.1f} Z")
            else:
                d = (f"M{x0:.1f},{top:.1f} V{bot - r:.1f} Q{x0:.1f},{bot:.1f} {x0 + r:.1f},{bot:.1f} H{x0 + bar_w - r:.1f} "
                     f"Q{x0 + bar_w:.1f},{bot:.1f} {x0 + bar_w:.1f},{bot - r:.1f} V{top:.1f} Z")
            parts.append(f'<path class="bar" d="{d}" fill="var(--s{slot})"/>')
            if value_labels and k <= 3 and n <= 12:
                ly = top - 5 if v > 0 else bot + 13
                parts.append(f'<text class="barlabel" x="{x0 + bar_w / 2:.1f}" y="{ly:.1f}" text-anchor="middle">{esc(fmt_y(v))}</text>')
    parts.append(f'<line class="axis" x1="{m["left"]}" x2="{width - m["right"]}" y1="{zero:.1f}" y2="{zero:.1f}"/>')
    for r in refs:
        py = y(r["value"])
        parts.append(f'<line class="ref" x1="{m["left"]}" x2="{width - m["right"]}" y1="{py:.1f}" y2="{py:.1f}"/>')
        parts.append(f'<text class="reflabel" x="{width - m["right"] + 6}" y="{py + 4:.1f}">{esc(r["label"])}</text>')
    parts.append(f'<rect class="band" x="0" y="{m["top"]}" width="0" height="{height - m["top"] - m["bottom"]}" visibility="hidden"/>')
    parts.append("</svg>")
    points = {"w": width, "h": height, "top": m["top"], "bottom": height - m["bottom"], "kind": "bar", "band": round(band, 1),
              "points": [{"x": round(c, 1), "label": str(categories[i]),
                          "rows": [{"name": s["name"], "value": fmt_y(s["y"][i]) if s["y"][i] is not None and np.isfinite(s["y"][i]) else "n/a",
                                    "slot": s.get("slot", j + 1), "dashed": False} for j, s in enumerate(series)]}
                         for i, c in enumerate(centers)]}
    legend = _legend([dict(s, kind="bar") for s in series])
    return _figure(chart_id, title, subtitle, "".join(parts), legend, _table(x_label, categories, series, fmt_y), points, note)


def dot_chart(chart_id: str, title: str, subtitle: str, categories, series, fmt_y, x_label: str, note: str = "",
              height: int = HEIGHT, y_min=None, y_max=None, connect: bool = True) -> str:
    """Markers per category for a few series, side by side within each
    category, optionally joined by thin lines. series: name, y, slot, hollow."""
    m = dict(MARGIN)
    m["right"] = 24
    width = WIDTH
    vals = [v for s in series for v in s["y"] if v is not None and np.isfinite(v)]
    ticks = nice_ticks(min(vals) if y_min is None else y_min, max(vals) if y_max is None else y_max)
    y = Scale(ticks[0], ticks[-1], height - m["bottom"], m["top"])
    n, k = len(categories), len(series)
    band = (width - m["left"] - m["right"]) / max(n, 1)
    centers = [m["left"] + band * (i + 0.5) for i in range(n)]
    offset = min(14.0, band / (k + 2))
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    parts += _axes(centers, [str(c) for c in categories], ticks, y, fmt_y, width, height, m)
    parts.append(f'<line class="axis" x1="{m["left"]}" x2="{width - m["right"]}" y1="{height - m["bottom"]:.1f}" y2="{height - m["bottom"]:.1f}"/>')
    for j, s in enumerate(series):
        slot = s.get("slot", j + 1)
        dx = (j - (k - 1) / 2) * offset
        pts = [(centers[i] + dx, y(v)) for i, v in enumerate(s["y"]) if v is not None and np.isfinite(v)]
        if connect and len(pts) > 1:
            path = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
            parts.append(f'<path class="line thin" d="{path}" stroke="var(--s{slot})"/>')
        for px, py in pts:
            if s.get("hollow"):
                parts.append(f'<circle class="dot" cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="var(--surface)" stroke="var(--s{slot})"/>')
            else:
                parts.append(f'<circle class="dot ring" cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="var(--s{slot})"/>')
    parts.append(f'<rect class="band" x="0" y="{m["top"]}" width="0" height="{height - m["top"] - m["bottom"]}" visibility="hidden"/>')
    parts.append("</svg>")
    points = {"w": width, "h": height, "top": m["top"], "bottom": height - m["bottom"], "kind": "bar", "band": round(band, 1),
              "points": [{"x": round(c, 1), "label": str(categories[i]),
                          "rows": [{"name": s["name"], "value": fmt_y(s["y"][i]) if s["y"][i] is not None and np.isfinite(s["y"][i]) else "n/a",
                                    "slot": s.get("slot", j + 1), "dashed": False} for j, s in enumerate(series)]}
                         for i, c in enumerate(centers)]}
    legend = _legend([dict(s, kind="dot") for s in series])
    return _figure(chart_id, title, subtitle, "".join(parts), legend, _table(x_label, categories, series, fmt_y), points, note)


SCRIPT = """
(function () {
  function show(fig, i) {
    var data = JSON.parse(fig.querySelector('.chart-data').textContent);
    var pts = data.points; if (!pts.length) return;
    i = Math.max(0, Math.min(pts.length - 1, i)); fig.dataset.idx = i;
    var p = pts[i], svg = fig.querySelector('svg'), tip = fig.querySelector('.tip');
    var scale = svg.getBoundingClientRect().width / data.w;
    var cross = svg.querySelector('.cross'), band = svg.querySelector('.band');
    if (cross) { cross.setAttribute('x1', p.x); cross.setAttribute('x2', p.x); cross.setAttribute('visibility', 'visible'); }
    if (band) { band.setAttribute('x', p.x - data.band / 2); band.setAttribute('width', data.band); band.setAttribute('visibility', 'visible'); }
    tip.textContent = '';
    var head = document.createElement('div'); head.className = 'tip-head'; head.textContent = p.label; tip.appendChild(head);
    p.rows.forEach(function (r) {
      var row = document.createElement('div'); row.className = 'tip-row';
      var key = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      key.setAttribute('width', '14'); key.setAttribute('height', '10');
      var ln = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      ln.setAttribute('x1', '1'); ln.setAttribute('x2', '13'); ln.setAttribute('y1', '5'); ln.setAttribute('y2', '5');
      ln.setAttribute('stroke', 'var(--s' + r.slot + ')'); ln.setAttribute('stroke-width', '2.5');
      if (r.dashed) ln.setAttribute('stroke-dasharray', '3 2');
      key.appendChild(ln);
      var v = document.createElement('strong'); v.textContent = r.value;
      var n = document.createElement('span'); n.textContent = r.name;
      row.appendChild(key); row.appendChild(v); row.appendChild(n); tip.appendChild(row);
    });
    tip.style.display = 'block';
    var left = p.x * scale + 12, maxLeft = svg.getBoundingClientRect().width - tip.offsetWidth - 4;
    if (left > maxLeft) left = p.x * scale - tip.offsetWidth - 12;
    tip.style.left = Math.max(0, left) + 'px'; tip.style.top = (data.top * scale) + 'px';
  }
  function hide(fig) {
    var svg = fig.querySelector('svg'); fig.querySelector('.tip').style.display = 'none';
    var c = svg.querySelector('.cross'), b = svg.querySelector('.band');
    if (c) c.setAttribute('visibility', 'hidden'); if (b) b.setAttribute('visibility', 'hidden');
  }
  document.querySelectorAll('figure.chart').forEach(function (fig) {
    var svg = fig.querySelector('svg'); if (!svg) return;
    var data = JSON.parse(fig.querySelector('.chart-data').textContent);
    svg.addEventListener('pointermove', function (e) {
      var rect = svg.getBoundingClientRect(), x = (e.clientX - rect.left) * data.w / rect.width;
      var best = 0, dist = Infinity;
      data.points.forEach(function (p, i) { var d = Math.abs(p.x - x); if (d < dist) { dist = d; best = i; } });
      show(fig, best);
    });
    svg.addEventListener('pointerleave', function () { hide(fig); });
    fig.addEventListener('focus', function () { show(fig, fig.dataset.idx ? +fig.dataset.idx : data.points.length - 1); });
    fig.addEventListener('blur', function () { hide(fig); });
    fig.addEventListener('keydown', function (e) {
      var i = fig.dataset.idx ? +fig.dataset.idx : data.points.length - 1;
      if (e.key === 'ArrowLeft') { show(fig, i - 1); e.preventDefault(); }
      else if (e.key === 'ArrowRight') { show(fig, i + 1); e.preventDefault(); }
      else if (e.key === 'Escape') { hide(fig); }
    });
  });
})();
"""

"""Writes the README figures in docs/ as standalone SVG files.

Runs the pricing (on the FRED files in data/cache, or with --sample on the
offline sample), renders the report, and turns four of its charts into SVG
files with their title, legend and note, in the report's light colors.

    python scripts/make_figures.py            # after `secondaries download`
    python scripts/make_figures.py --sample
"""

from __future__ import annotations

import argparse
import pathlib
import re
import textwrap

from secondaries import data, pipeline, report

FIGURES = {"implied": "implied.svg", "age-2024": "age_check.svg", "grid": "returns.svg", "backtest": "backtest.svg", "daily": "daily.svg"}
COLORS = {"--surface": "#ffffff", "--ink": "#191919", "--ink-2": "#666666", "--ink-3": "#8a8a8a", "--grid": "#e7e7e7",
          "--axis": "#c2c2c2", "--s1": "#257de0", "--s2": "#f47230", "--s3": "#00b894", "--s4": "#f2a600"}
STYLE = """
.grid { stroke: #e7e7e7; stroke-width: 1; } .axis { stroke: #c2c2c2; stroke-width: 1; }
.tick { fill: #666666; font-size: 12px; } .ref { stroke: #666666; stroke-width: 1.5; stroke-dasharray: 6 4; }
.reflabel, .endlabel { fill: #191919; font-size: 12px; } .barlabel { fill: #666666; font-size: 11px; }
.line { fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; } .line.thin { stroke-width: 1.25; opacity: 0.55; }
.dot { stroke-width: 2; } .dot.ring { stroke: #ffffff; } .title { font-size: 15px; font-weight: 600; fill: #191919; }
.subtitle, .legendtext, .note { font-size: 12.5px; fill: #666666; }
"""


def colors(text: str) -> str:
    for var, hex_ in COLORS.items():
        text = text.replace(f"var({var})", hex_)
    return text


def lines(text: str, width: int, x: float, y: float, cls: str, step: float = 16) -> tuple[str, float]:
    out = []
    for i, part in enumerate(textwrap.wrap(re.sub(r"<[^>]+>", "", text), width)):
        out.append(f'<text class="{cls}" x="{x}" y="{y + i * step:.0f}">{part}</text>')
    return "".join(out), y + len(out) * step


def standalone(figure: str) -> str:
    title = re.search(r'<span class="title">(.*?)</span>', figure, re.S).group(1)
    subtitle = re.search(r'<span class="subtitle">(.*?)</span>', figure, re.S).group(1)
    note = re.search(r'<p class="note">(.*?)</p>', figure, re.S)
    keys = re.findall(r'<span class="key">(<svg[^>]*>.*?</svg>)(.*?)</span>', figure, re.S)
    plot = re.search(r'<div class="plot"><svg viewBox="0 0 (\d+) (\d+)"[^>]*>(.*?)</svg>', figure, re.S)
    w, h, inner = int(plot.group(1)), int(plot.group(2)), plot.group(3)
    head, y = lines(title, 95, 0, 18, "title", 19)
    sub, y = lines(subtitle, 110, 0, y + 2, "subtitle")
    head += sub
    if keys:
        x = 0.0
        y += 8
        for key_svg, name in keys:
            inner_key = re.search(r"<svg([^>]*)>(.*)</svg>", key_svg, re.S)
            kw = float(re.search(r'width="(\d+)"', inner_key.group(1)).group(1))
            head += f'<g transform="translate({x:.0f},{y - 10:.0f})">{inner_key.group(2)}</g>'
            head += f'<text class="legendtext" x="{x + kw + 6:.0f}" y="{y:.0f}">{name}</text>'
            x += kw + 24 + 7.0 * len(re.sub(r"&[^;]+;", "x", name))
        y += 8
    top = y + 4
    foot, end = lines(note.group(1), 110, 0, top + h + 14, "note") if note else ("", top + h)
    height = end + 6
    width = w + 40  # room for end labels past the plot's right margin
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-8 -4 {width + 16} {height + 8:.0f}" width="{width + 16}" '
            f'height="{height + 8:.0f}" font-family="system-ui, -apple-system, Segoe UI, sans-serif">'
            f'<style>{STYLE}</style><rect x="-8" y="-4" width="{width + 16}" height="{height + 8:.0f}" fill="#ffffff"/>'
            f'{colors(head)}<g transform="translate(0,{top:.0f})">{colors(inner)}</g>{foot}</svg>\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("docs"))
    args = parser.parse_args()
    results = pipeline.run(data.load_dataset(sample=args.sample))
    html = report.render(results)
    figures = {m.group(1): m.group(0) for m in re.finditer(r'<figure class="chart" id="([^"]+)".*?</figure>', html, re.S)}
    args.out.mkdir(parents=True, exist_ok=True)
    for key, name in FIGURES.items():
        (args.out / name).write_text(standalone(figures[key]))
        print(f"{args.out / name}")


if __name__ == "__main__":
    main()

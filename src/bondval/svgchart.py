"""Dependency-free SVG charts.

Replaces matplotlib (~25 MB of wheels) to keep the cold Docker build well inside the
3-minute build+run budget. Charts render natively on GitHub and in any browser.
"""

from __future__ import annotations

import html
import math

INK, MUTED, GRID = "#1f2933", "#6b7280", "#e4e7eb"
W, H = 640, 300
PAD_L, PAD_R, PAD_T, PAD_B = 60, 20, 40, 48


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    step = 10 ** math.floor(math.log10((hi - lo) / n))
    for m in (1, 2, 2.5, 5, 10):
        if (hi - lo) / (step * m) <= n:
            step *= m
            break
    start = math.ceil(lo / step) * step
    ticks, v = [], start
    while v <= hi + 1e-12:
        ticks.append(round(v, 10))
        v += step
    return ticks


def _fmt(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 10 or v == int(v) else f"{v:.2f}".rstrip("0").rstrip(".")


class _Frame:
    def __init__(self, xlo, xhi, ylo, yhi, w=W, h=H):
        self.xlo, self.xhi, self.ylo, self.yhi, self.w, self.h = xlo, xhi, ylo, yhi, w, h

    def x(self, v):
        return PAD_L + (v - self.xlo) / (self.xhi - self.xlo or 1) * (self.w - PAD_L - PAD_R)

    def y(self, v):
        return self.h - PAD_B - (v - self.ylo) / (self.yhi - self.ylo or 1) * (self.h - PAD_T - PAD_B)


def _open(title: str, w=W, h=H) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'font-family="system-ui,-apple-system,Segoe UI,sans-serif" font-size="11">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{PAD_L}" y="22" font-size="14" font-weight="600" fill="{INK}">{html.escape(title)}</text>',
    ]


def _axes(fr: _Frame, xlabel: str, ylabel: str, xticks=None, xticklabels=None) -> list[str]:
    out = []
    for t in _nice_ticks(fr.ylo, fr.yhi):
        yy = fr.y(t)
        out.append(f'<line x1="{PAD_L}" x2="{fr.w - PAD_R}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{PAD_L - 6}" y="{yy + 4:.1f}" text-anchor="end" fill="{MUTED}">{_fmt(t)}</text>')
    xt = xticks if xticks is not None else _nice_ticks(fr.xlo, fr.xhi)
    labels = xticklabels if xticklabels is not None else [_fmt(t) for t in xt]
    for t, lab in zip(xt, labels, strict=True):
        xx = fr.x(t)
        out.append(f'<text x="{xx:.1f}" y="{fr.h - PAD_B + 16}" text-anchor="middle" fill="{MUTED}">{html.escape(str(lab))}</text>')
    out.append(f'<text x="{(PAD_L + fr.w - PAD_R) / 2}" y="{fr.h - 10}" text-anchor="middle" fill="{INK}">{html.escape(xlabel)}</text>')
    out.append(
        f'<text transform="translate(14,{(PAD_T + fr.h - PAD_B) / 2}) rotate(-90)" text-anchor="middle" fill="{INK}">{html.escape(ylabel)}</text>'
    )
    return out


def _legend(items: list[tuple[str, str, str]], x: float, y: float) -> list[str]:
    out = []
    for i, (label, color, dash) in enumerate(items):
        yy = y + i * 16
        out.append(f'<line x1="{x}" x2="{x + 22}" y1="{yy}" y2="{yy}" stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}"/>')
        out.append(f'<text x="{x + 28}" y="{yy + 4}" fill="{INK}">{html.escape(label)}</text>')
    return out


def line_chart(series, title, xlabel, ylabel, ylim=None, xlim=None, hline=None, vline=None,
               xticks=None, xticklabels=None, legend_at=(PAD_L + 14, PAD_T + 14)) -> str:
    """series: list of dicts {label, x, y, color, dash?, marker?}."""
    xs = [v for s in series for v in s["x"] if v == v]
    ys = [v for s in series for v in s["y"] if v == v]
    xlo, xhi = xlim or (min(xs), max(xs))
    ylo, yhi = ylim or (min(ys), max(ys))
    fr = _Frame(xlo, xhi, ylo, yhi)
    out = _open(title) + _axes(fr, xlabel, ylabel, xticks, xticklabels)
    if hline is not None:
        out.append(f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{fr.y(hline):.1f}" y2="{fr.y(hline):.1f}" stroke="{INK}" stroke-dasharray="5 4"/>')
    if vline is not None:
        out.append(f'<line x1="{fr.x(vline):.1f}" x2="{fr.x(vline):.1f}" y1="{PAD_T}" y2="{H - PAD_B}" stroke="#c0392b" stroke-width="1.5"/>')
    for s in series:
        pts = [(fr.x(a), fr.y(b)) for a, b in zip(s["x"], s["y"], strict=True) if b == b]
        if not pts:
            continue
        d = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        out.append(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="2.2" stroke-dasharray="{s.get("dash", "")}" points="{d}"/>')
        if s.get("marker"):
            out += [f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{s["color"]}"/>' for px, py in pts]
    out += _legend([(s["label"], s["color"], s.get("dash", "")) for s in series], *legend_at)
    out.append("</svg>")
    return "\n".join(out)


def bar_chart(labels, values, title, ylabel, colors=None, ylim=None, hline=None, value_fmt="{:.1f}") -> str:
    ylo, yhi = ylim or (0, max(values) * 1.15)
    fr = _Frame(-0.5, len(labels) - 0.5, ylo, yhi)
    out = _open(title) + _axes(fr, "", ylabel, list(range(len(labels))), labels)
    bw = (W - PAD_L - PAD_R) / len(labels) * 0.6
    for i, v in enumerate(values):
        c = (colors or ["#2f6fdf"] * len(values))[i]
        x0 = fr.x(i) - bw / 2
        y0 = fr.y(max(v, ylo))
        out.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{fr.y(ylo) - y0:.1f}" fill="{c}"/>')
        out.append(f'<text x="{fr.x(i):.1f}" y="{y0 - 5:.1f}" text-anchor="middle" fill="{INK}">{value_fmt.format(v)}</text>')
    if hline is not None:
        out.append(f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{fr.y(hline):.1f}" y2="{fr.y(hline):.1f}" stroke="{INK}" stroke-dasharray="5 4"/>')
    out.append("</svg>")
    return "\n".join(out)


def barh_chart(labels, values, title, xlabel, colors=None, value_fmt="{:.1f}") -> str:
    h = PAD_T + 34 * len(labels) + PAD_B
    left = 130
    xmax = max(values) * 1.18
    out = _open(title, W, h)
    for t in _nice_ticks(0, xmax):
        xx = left + t / xmax * (W - left - PAD_R)
        out.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{PAD_T}" y2="{h - PAD_B}" stroke="{GRID}"/>')
        out.append(f'<text x="{xx:.1f}" y="{h - PAD_B + 16}" text-anchor="middle" fill="{MUTED}">{_fmt(t)}</text>')
    for i, (lab, v) in enumerate(zip(labels, values, strict=True)):
        y0 = PAD_T + 8 + i * 34
        wv = v / xmax * (W - left - PAD_R)
        c = (colors or ["#2f6fdf"] * len(values))[i]
        out.append(f'<text x="{left - 8}" y="{y0 + 15}" text-anchor="end" fill="{INK}">{html.escape(lab)}</text>')
        out.append(f'<rect x="{left}" y="{y0}" width="{wv:.1f}" height="22" fill="{c}"/>')
        out.append(f'<text x="{left + wv + 6:.1f}" y="{y0 + 15}" fill="{INK}">{value_fmt.format(v)}</text>')
    out.append(f'<text x="{(left + W - PAD_R) / 2}" y="{h - 10}" text-anchor="middle" fill="{INK}">{html.escape(xlabel)}</text>')
    out.append("</svg>")
    return "\n".join(out)

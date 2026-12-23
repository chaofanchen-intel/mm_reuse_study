"""Small SVG helpers for the G6 deep-dive report (no external deps).

Every chart is drawn from numbers passed in by build.py, which reads them from
result files; nothing here holds data.
"""
from __future__ import annotations

from html import escape

MS = "#0f766e"      # M* (teal, same role as the deck's Teal)
VO = "#c2410c"      # vLLM-Omni (orange, the deck's Orange)
INK = "#182230"
MUTED = "#596579"
LINE = "#d9e0e8"
GRID = "#e8edf3"
PALE_MS = "#cfe7e4"
PALE_VO = "#f6dccb"
GRAY = "#9aa4b2"
PALE_GRAY = "#e6e9ee"
CHG = "#6d28d9"       # 本研究相对上游的改动（时序图、流程图里统一用这个颜色）
PALE_CHG = "#ede9fe"


def tw(s, size=12) -> float:
    """估算文字宽度：中日韩字符按 1 个字号宽，其余按 0.58。"""
    return sum(size if ord(c) > 0x2e80 else size * 0.58 for c in str(s))


def esc(s) -> str:
    return escape(str(s), quote=True)


def svg(w, h, body, title=""):
    t = f"<title>{esc(title)}</title>" if title else ""
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" role="img" aria-label="{esc(title)}" '
            f'xmlns="http://www.w3.org/2000/svg" font-size="12" fill="{INK}">{t}{body}</svg>')


def text(x, y, s, size=12, anchor="start", color=INK, weight="normal", cls=""):
    c = f' class="{cls}"' if cls else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" '
            f'font-weight="{weight}"{c}>{esc(s)}</text>')


def rect(x, y, w, h, fill, stroke="none", rx=3, sw=1, extra=""):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{extra}/>')


def line(x1, y1, x2, y2, color=LINE, sw=1, dash="", marker=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{sw}"{d}{m}/>'


def defs():
    """Arrow heads and the hatch used for 'served from cache'."""
    return ('<defs>'
            f'<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>'
            f'<marker id="ahm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker>'
            f'<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            f'<rect width="6" height="6" fill="#eef1f5"/><line x1="0" y1="0" x2="0" y2="6" stroke="{GRAY}" stroke-width="2"/></pattern>'
            '</defs>')


def box(x, y, w, h, title, lines=(), fill="#fff", stroke=LINE, title_color=INK, size=12, rx=8):
    out = [rect(x, y, w, h, fill, stroke, rx=rx, sw=1.2)]
    out.append(text(x + w / 2, y + 18, title, size=size + 1, anchor="middle", color=title_color, weight="bold"))
    for i, s in enumerate(lines):
        out.append(text(x + w / 2, y + 36 + i * 16, s, size=size - 1, anchor="middle", color=MUTED))
    return "".join(out)


def arrow(x1, y1, x2, y2, label="", color=INK, dash="", above=True, size=11, lcolor=None):
    mk = "ah" if color == INK else "ahm"
    out = [line(x1, y1, x2, y2, color, 1.4, dash, mk)]
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        out.append(text(mx, my - 6 if above else my + 14, label, size=size, anchor="middle", color=lcolor or color))
    return "".join(out)


def sequence(lanes, msgs, width=1100, top=72, step=34, lane_w=None, notes=None, title="", legend=""):
    """A sequence diagram. lanes: [(name, subtitle, color)]; msgs: list of dicts
    {f, t, label, dash?, note?, y?(row)} or {'span': lane, 'label':..., 'rows': n} for a note box on a lane,
    or {'divider': label}. 'chg': True marks a step this study changed (purple, with a 改 badge);
    legend: text shown under the lane heads (e.g. what purple means)."""
    for m in msgs:
        if m.get("chg"):
            if "span" in m:
                m.setdefault("fill", PALE_CHG)
                m.setdefault("stroke", CHG)
                m.setdefault("color", CHG)
            elif "divider" not in m:
                m.setdefault("color", CHG)
                m.setdefault("lcolor", CHG)
    if legend:
        top += 22
    n = len(lanes)
    lane_w = lane_w or width / n
    xs = [lane_w * (i + 0.5) for i in range(n)]
    for m in msgs:
        if m.get("note") and "rows" not in m:
            m["rows"] = 1.5
    rows = 0
    for m in msgs:
        rows += m.get("rows", 1)
    height = top + rows * step + 30
    out = [defs()]
    for (name, sub, color), x in zip(lanes, xs):
        out.append(rect(x - 105, 6, 210, 40, "#fff", color, rx=8, sw=1.6))
        out.append(text(x, 23, name, 13, "middle", color, "bold"))
        out.append(text(x, 39, sub, 11, "middle", MUTED))
        out.append(line(x, 46, x, height - 8, GRID, 2))
    if legend:
        out.append(rect(10, 52, 14, 14, PALE_CHG, CHG, rx=3))
        out.append(text(30, 64, legend, 11.5, "start", CHG, "bold"))
    y = top
    for m in msgs:
        r = m.get("rows", 1)
        if "divider" in m:
            out.append(line(10, y + 6, width - 10, y + 6, LINE, 1, "4 4"))
            out.append(rect(14, y - 6, len(m["divider"]) * 13 + 16, 22, "#f4f6f9", rx=4))
            out.append(text(22, y + 10, m["divider"], 12, "start", MUTED, "bold"))
        elif "span" in m:
            i = m["span"]
            x = xs[i]
            w = m.get("w", 300)
            nl = len(m["label"].split("\n"))
            hh = max(r * step - 8, nl * 15 + 8)
            cx = min(max(x, w / 2 + 6), width - w / 2 - 6)
            out.append(rect(cx - w / 2, y - 12, w, hh, m.get("fill", "#f4f6f9"), m.get("stroke", LINE), rx=6, sw=1.6 if m.get("chg") else 1))
            if m.get("chg"):
                out.append(rect(cx + w / 2 - 22, y - 20, 26, 16, CHG, rx=4))
                out.append(text(cx + w / 2 - 9, y - 8, "改", 10.5, "middle", "#fff", "bold"))
            for k, s in enumerate(m["label"].split("\n")):
                out.append(text(cx, y + 4 + k * 15, s, 11, "middle", m.get("color", INK)))
        else:
            x1, x2 = xs[m["f"]], xs[m["t"]]
            color = m.get("color", INK)
            out.append(arrow(x1 + (6 if x2 > x1 else -6), y + 4, x2 - (6 if x2 > x1 else -6), y + 4,
                             "", color, m.get("dash", "")))
            lx = (x1 + x2) / 2
            lab = ("【改】" if m.get("chg") else "") + m["label"]
            out.append(text(lx, y - 2, lab, 11.5, "middle", m.get("lcolor", color),
                            "bold" if m.get("bold") or m.get("chg") else "normal"))
            if m.get("note"):
                out.append(text(lx, y + 18, m["note"], 10.5, "middle", MUTED))
        y += r * step
    return svg(width, height, "".join(out), title)


def hbars(rows, width=760, label_w=230, bar_h=18, gap=8, vmax=None, unit="ms", title="", groups=None, ticks=None):
    """Horizontal bars, one value each. rows: [(label, value, color, note?)]; groups: [(index, title)] headers."""
    vmax = vmax or max(r[1] for r in rows) * 1.12
    plot_w = width - label_w - 70
    y = 26
    out = []
    ticks = ticks or _ticks(vmax)
    heads = dict(groups or [])
    body = []
    for i, r in enumerate(rows):
        if i in heads:
            y += 6
            body.append(text(8, y + 12, heads[i], 12.5, "start", INK, "bold"))
            y += 20
        label, v, color = r[0], r[1], r[2]
        note = r[3] if len(r) > 3 else ""
        body.append(text(label_w - 8, y + bar_h - 4, label, 12, "end", INK))
        w = plot_w * v / vmax
        body.append(rect(label_w, y, w, bar_h, color, rx=4))
        body.append(text(label_w + w + 6, y + bar_h - 4, f"{v:g} {unit}" + (f"  {note}" if note else ""), 11.5, "start", INK))
        y += bar_h + gap
    height = y + 18
    for t in ticks:
        x = label_w + plot_w * t / vmax
        out.append(line(x, 20, x, height - 14, GRID, 1))
        out.append(text(x, height - 2, f"{t:g}", 10.5, "middle", MUTED))
    return svg(width, height, "".join(out) + "".join(body), title)


def _ticks(vmax):
    for step in (10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if vmax / step <= 8:
            return [k * step for k in range(int(vmax // step) + 1)]
    return [0, vmax]


def stacked(rows, segs, width=980, label_w=250, bar_h=24, gap=14, vmax=None, title="", unit="ms", legend=True):
    """Horizontal stacked bars. segs: [(key, name, color, text_color)]; rows: [(label, {key: v}, total_note)]."""
    vmax = vmax or max(sum(r[1].values()) for r in rows) * 1.08
    plot_w = width - label_w - 90
    top = 44 if legend else 16
    out = []
    if legend:
        lx = label_w
        for key, name, color, _ in segs:
            out.append(rect(lx, 8, 14, 14, color, rx=3))
            out.append(text(lx + 19, 20, name, 11.5, "start", INK))
            lx += 30 + tw(name, 11.5)
    y = top
    for label, vals, note in rows:
        out.append(text(label_w - 8, y + bar_h - 7, label, 12, "end", INK))
        x = label_w
        for key, name, color, tc in segs:
            v = vals.get(key, 0) or 0
            if v <= 0:
                continue
            w = plot_w * v / vmax
            out.append(rect(x, y, w - 1.5, bar_h, color, rx=3))
            if w > 26:
                out.append(text(x + w / 2, y + bar_h - 8, f"{v:g}", 11, "middle", tc))
            x += w
        out.append(text(x + 6, y + bar_h - 7, note, 11.5, "start", INK, "bold"))
        y += bar_h + gap
    height = y + 4
    return svg(width, height, "".join(out), title)


def grouped(cats, series, width=900, height=300, vmax=None, unit="ms", title="", ylabel=""):
    """Vertical grouped bars. cats: [label]; series: [(name, color, [values or None])]."""
    vmax = vmax or max(v for _, _, vs in series for v in vs if v is not None) * 1.15
    left, right, top, bottom = 56, 16, 58, 54
    _lp, _lx, _row = [], left, 0
    for name, color, _ in series:
        _w = 30 + tw(name, 12)
        if _lx + _w > width - right and _lx > left:
            _lx, _row = left, _row + 1
        _lp.append((name, color, _lx, _row)); _lx += _w
    top += 20 * _row
    pw, ph = width - left - right, height - top - bottom
    out = []
    for t in _ticks(vmax):
        y = top + ph - ph * t / vmax
        out.append(line(left, y, width - right, y, GRID, 1))
        out.append(text(left - 6, y + 4, f"{t:g}", 10.5, "end", MUTED))
    if ylabel:
        out.append(text(left - 44, top - 12, ylabel, 11.5, "start", MUTED))
    ng, ns = len(cats), len(series)
    gw = pw / ng
    bw = min(34, gw * 0.8 / ns)
    for gi, c in enumerate(cats):
        gx = left + gw * gi + (gw - bw * ns) / 2
        for si, (name, color, vs) in enumerate(series):
            v = vs[gi]
            x = gx + si * bw
            if v is None:
                out.append(text(x + bw / 2, top + ph - 4, "–", 11, "middle", MUTED))
                continue
            h = ph * v / vmax
            out.append(rect(x + 1, top + ph - h, bw - 2, h, color, rx=3))
            out.append(text(x + bw / 2, top + ph - h - 4, f"{v:g}", 11.5, "middle", INK))
        for k, s in enumerate(c.split("\n")):
            out.append(text(left + gw * gi + gw / 2, top + ph + 18 + k * 15, s, 12, "middle", INK))
    out.append(line(left, top + ph, width - right, top + ph, MUTED, 1))
    for name, color, lx, row in _lp:
        out.append(rect(lx, 8 + 20 * row, 14, 14, color, rx=3))
        out.append(text(lx + 19, 20 + 20 * row, name, 12))
    return svg(width, height, "".join(out), title)


def token_bar(segs, width=980, h=26, label="", label_w=210, total=None, title=""):
    """One prompt as a token strip. segs: [(tokens, kind, text)], kind in {'hit','new','warm'}."""
    total = total or sum(s[0] for s in segs)
    pw = width - label_w - 10
    out = [defs(), text(label_w - 8, h - 8, label, 12, "end")]
    x = label_w
    fills = {"hit": "url(#hatch)", "new": None, "pad": "#fff"}
    for tok, kind, s, color in segs:
        w = pw * tok / total
        fill = fills.get(kind) or color
        out.append(rect(x, 2, w - 1.5, h - 4, fill, LINE if kind == "hit" else "none", rx=3))
        if w > 40:
            tc = INK if kind == "hit" else "#fff"
            out.append(text(x + w / 2, h - 9, s, 10.5, "middle", tc))
        x += w
    return svg(width, h + 2, "".join(out), title)

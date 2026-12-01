"""Site pieces: the page shell (main header with search, experiment list, tabs) and small charts drawn on the server (HTML bars,
interval rows, repeat dots, calibration SVG). Input: ready HTML pieces and numbers. Output: HTML text. Used by site/build.py and pages.py.
The only JavaScript is search.js (the search box)."""
import html

e = html.escape
MENU = [("index.html", "Home"), ("experiments.html", "Experiments"), ("methods.html", "Methods"), ("data.html", "Data"), ("world.html", "World")]
VERDICT = {"held": "good", "failed": "bad", "inconclusive": "warn", "root": "accent"}


def n(x, digits=3):
    return f"{x:.{digits}f}"


def shell(title, active, body, side=""):
    """Frame of every page. active: selected menu link. side: experiment list on the left (experiment pages only)."""
    menu = "".join(f'<a href="{h}" class="{"on" if h == active else ""}">{label}</a>' for h, label in MENU)
    search = ('<form class="search" role="search"><input id="q" type="search" placeholder="Search experiments" autocomplete="off" '
              'aria-label="Search experiments"><div id="hits" class="hits" hidden></div></form>')
    mobile = f'<details class="side-mobile"><summary>All experiments</summary><nav class="side">{side}</nav></details>'
    inner = f'<div class="layout"><nav class="side desktop">{side}</nav><div class="page">{mobile}{body}</div></div>' if side else f'<div class="page">{body}</div>'
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<meta name="color-scheme" content="light"><meta name="robots" content="noindex"><title>{e(title)}</title>'
            f'<link rel="stylesheet" href="style.css"></head><body><header class="top"><a class="brand" href="index.html">simulation-engine</a>'
            f'{search}<nav class="menu">{menu}</nav></header><main>{inner}</main><script src="search.js"></script></body></html>')


def show(value):
    """A setup value as text: None reads as 'default'."""
    return "default" if value is None else str(value)


def badge(verdict):
    return f'<span class="badge {VERDICT.get(verdict, "")}"><span class="dot {VERDICT.get(verdict, "")}"></span>{e(verdict or "no verdict")}</span>'


def experiment_list(experiments, selected):
    """Experiments on the far left, grouped by date (newest on top), with a verdict dot."""
    parts, day = [], None
    for d in experiments:
        if d["name"][:10] != day:
            day = d["name"][:10]
            parts.append(f"<h2>{day}</h2>")
        dot = "accent" if d["plan"]["parent"] is None and d["result"] else VERDICT.get(d["verdict"], "")
        parts.append(f'<a href="{d["name"]}.html" class="{"on" if d is selected else ""}"><b><span class="dot {dot}"></span> {e(d["name"][16:])}</b>'
                     f'<small>{d["name"][11:13]}:{d["name"][13:15]} · {e(d["setup"]["predictor"])} · {e(d["setup"]["persona"])}</small></a>')
    return "".join(parts)


def tabs(d, active):
    t = [("", "Abstract"), ("-results", "Results"), ("-code", "Code")] + ([("-prompts", "Prompts")] if d.get("prompts") else [])
    return '<nav class="tabs">' + "".join(f'<a href="{d["name"]}{suffix}.html" class="{"on" if suffix == active else ""}">{label}</a>'
                                          for suffix, label in t) + "</nav>"


def kpi(title, value, sub="", cls=""):
    return f'<div class="kpi"><h3>{title}</h3><div class="v">{value}</div><div class="f {cls}">{sub}</div></div>'


def bars(rows, ref=None, scale=None):
    """rows: (label, blue value, grey value or None, text on the right). ref: dashed line on every row (e.g. the constant).
    scale: value of a full bar (1 for probabilities); default a bit above the largest value, so no bar is ever full."""
    full = scale or 1.15 * max([max(m, g or 0) for _, m, g, _ in rows] + [ref or 0]) or 1
    line = f'<b class="ref" style="left:{100 * ref / full:.1f}%"></b>' if ref is not None else ""
    return "<div>" + "".join(
        f'<div class="bar-row"><span>{e(label)}</span><div class="track">{line}<i style="width:{100 * m / full:.1f}%"></i>'
        + (f'<i class="g" style="width:{100 * g / full:.1f}%"></i>' if g is not None else "")
        + f'</div><small>{right}</small></div>' for label, m, g, right in rows) + "</div>"


def intervals(rows, goal=None):
    """Differences with their 95% interval. rows: (label, value, low, high). Zero is the solid line; goal (the change the
    hypothesis predicted) the dashed one. The scale is symmetric around zero."""
    span = 1.15 * max([abs(v) for _, *vs in rows for v in vs] + [abs(goal or 0), 1e-9])
    x = lambda v: 50 + 50 * v / span
    mark = f'<b class="ref" style="left:{x(goal):.1f}%"></b>' if goal is not None else ""
    return "<div>" + "".join(
        f'<div class="bar-row"><span>{e(label)}</span><div class="track ci"><b class="zero"></b>{mark}'
        f'<u style="left:{x(min(lo, hi)):.1f}%;width:{x(max(lo, hi)) - x(min(lo, hi)):.1f}%"></u><s style="left:{x(v):.1f}%"></s></div>'
        f'<small>{v:+.4f}</small></div>' for label, v, lo, hi in rows) + "</div>"


def dots(values, label, low, high):
    """One dot per repeat, drawn on the metric's 95% sampling interval (the line). Dots close together = run-to-run noise
    is small next to sampling uncertainty."""
    lo, hi = min(low, *values), max(high, *values)
    x = lambda v: 100 * (v - lo) / ((hi - lo) or 1)
    sd = (sum((v - sum(values) / len(values)) ** 2 for v in values) / (len(values) - 1)) ** .5
    return (f'<div class="bar-row"><span>{e(label)}</span><div class="track strip">' + "".join(f'<s style="left:{x(v):.1f}%"></s>' for v in values)
            + f'</div><small>sd {n(sd, 4)}</small></div>')


def calibration(bins):
    """Square SVG: predicted on x, actual on y; the diagonal is a perfect forecast, dot size is the number of cells."""
    x = lambda v: 40 + 260 * v
    y = lambda v: 300 - 260 * v
    most = max(b["n"] for b in bins)
    points = "".join(f'<circle class="point" cx="{x(b["predicted"]):.1f}" cy="{y(b["actual"]):.1f}" r="{3 + 9 * (b["n"] / most) ** .5:.1f}"/>'
                     for b in bins)
    return (f'<div class="chart square"><svg viewBox="0 0 320 340" role="img" aria-label="Calibration">'
            f'<line class="grid" x1="40" y1="300" x2="300" y2="300"/><line class="grid" x1="40" y1="40" x2="40" y2="300"/>'
            f'<line class="grid" x1="40" y1="300" x2="300" y2="40"/>{points}'
            f'<text class="axis" x="40" y="320">0</text><text class="axis" x="300" y="320" text-anchor="end">predicted 1</text>'
            f'<text class="axis" x="34" y="48" text-anchor="end">1</text><text class="axis" x="46" y="30">actual</text></svg></div>')


def chart(title, inner, how_to_read):
    """One chart section: title, chart, and one 'how to read' sentence below."""
    return f'<section class="panel"><h2>{title}</h2>{inner}<p class="note">{how_to_read}</p></section>'


def code_block(path, text):
    first_line = text.split('"""')[1].split("\n")[0] if text.count('"""') >= 2 else ""
    return f'<details><summary><code>{e(path)}</code> {e(first_line)}</summary><div class="body code"><pre>{e(text)}</pre></div></details>'

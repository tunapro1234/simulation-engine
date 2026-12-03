"""Site pieces: the page shell (main header with search, experiment list, tabs) and small charts drawn on the server
(HTML bars, interval rows, repeat dots, calibration SVG).
Input: ready HTML pieces and numbers. Output: HTML text. Used by site/build.py and pages.py.
The only JavaScript is search.js (the search box) and code.js (the Code tab file browser)."""
import html
import re
import pathlib

MENU = [
    ("index.html", "Home"),
    ("experiments.html", "Experiments"),
    ("methods.html", "Methods"),
    ("data.html", "Data"),
    ("research.html", "Research"),
    ("world.html", "World"),
]
NOTE_PAGES = {"experiments.html", "methods.html", "data.html", "research.html"}  # menu sections with "Add a note / suggest" (ask/note.html)
VIEWS = [("experiments.html", "All"), ("plan.html", "Planned"), ("search.html", "Search")]  # the Experiments views
VERDICT = {"held": "good", "failed": "bad", "inconclusive": "warn", "root": "accent"}  # verdict -> css colour class


def escape(text):
    """Text made safe to put inside HTML."""
    return html.escape(text)


def sig3(value):
    """A small score with 3 significant digits, at least 3 decimals: 0.0832, 0.100, 0.00641 (REES46), 0.000183."""
    import math
    if not value:
        return "0.000"
    return f"{value:.{max(3, 2 - math.floor(math.log10(abs(value))))}f}"


def number(value, digits=3):
    return f"{value:.{digits}f}"


def views(current):
    """The quiet row of links on top of the Experiments, Plan and Search pages (Tuna, 3 Dec: not on Home)."""
    links = "".join(f'<a href="{href}" class="{"on" if href == current else ""}">{label}</a>' for href, label in VIEWS)
    return f'<nav class="views">{links}</nav>'


def shell(title, active, body, side=""):
    """Frame of every page. active: selected menu link. side: experiment list on the left (experiment pages only)."""
    menu = ""
    for href, label in MENU:
        selected = "on" if href == active else ""
        menu += f'<a href="{href}" class="{selected}">{label}</a>'
    search = (
        '<form class="search" role="search">'
        '<input id="q" type="search" placeholder="Search experiments" autocomplete="off" '
        'aria-label="Search experiments">'
        '<div id="hits" class="hits" hidden></div>'
        "</form>"
    )
    if active in NOTE_PAGES and not side:   # not on experiment pages: they have their own ask box
        note = (pathlib.Path(__file__).resolve().parent.parent / "ask/note.html").read_text()
        body = body.replace('<section class="head">', '<section class="head">' + note, 1)
    if side:
        desktop_list = f'<nav class="side desktop">{side}</nav>'
        mobile_list = (f'<details class="side-mobile"><summary>All experiments</summary>'
                       f'<nav class="side">{side}</nav></details>')
        inner = f'<div class="layout">{desktop_list}<div class="page">{mobile_list}{body}</div></div>'
    else:
        inner = f'<div class="page">{body}</div>'
    head = (
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta name="color-scheme" content="light">'
        '<meta name="robots" content="noindex">'
        f"<title>{escape(title)}</title>"
        '<link rel="stylesheet" href="style.css">'
    )
    brand = '<a class="brand" href="index.html">simulation-engine</a>'
    find = ('<button class="find" type="button" aria-label="Search experiments" aria-expanded="false">'  # phones only
            '<svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.5" '
            'fill="none" stroke="currentColor" stroke-width="1.7"/><path d="M12.6 12.6 17 17" stroke="currentColor" '
            'stroke-width="1.7" stroke-linecap="round"/></svg></button>')
    top = f'<header class="top">{brand}{find}{search}<nav class="menu">{menu}</nav></header>'
    body_html = f'<body>{top}<main>{inner}</main><script src="search.js"></script></body>'
    return f'<!doctype html><html lang="en"><head>{head}</head>{body_html}</html>'


GUARDS = {"usd_limit", "batch"}  # spending guards, not method changes: never shown as a change (omega-main, 3 Dec)
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
ID_DAYS = {}  # HHMM -> the days with an experiment at that time; build.py fills it. One HHMM can exist on two days


def short_id(name):
    """'3 Dec 1200' from '2026-12-03-1200-...': an HHMM alone is ambiguous across days (1200 is on 2 and 3 Dec)."""
    return f"{int(name[8:10])} {MONTHS[int(name[5:7]) - 1]} {name[11:15]}"


def dated_ids(text, own):
    """Text written for experiment `own` (question, abstract): a bare HHMM that names experiments on more than one day
    gets the day of `own` in front ('1200' -> '2 Dec 1200'), when that day has it. Unique HHMMs stay as written."""
    day = own[:10]

    def fix(m):
        hhmm, before = m.group(1), text[max(0, m.start() - 4):m.start()]
        days = ID_DAYS.get(hhmm, ())
        if len(days) < 2 or day not in days or before[:3] in MONTHS:
            return hhmm
        return short_id(f"{day}-{hhmm}")
    return re.sub(r"(?<![\w:.,/-])(\d{4})(?!\w|[.,]\d|[:/%-])", fix, text) if text else text


LOCAL_GPU = "NVIDIA GeForce RTX 3060"  # the server's own card: no money per run


def duration(seconds):
    """Seconds in human units: 6 s, 3 min, 81 min, 2.5 h."""
    if seconds < 1:
        return "under 1 s"
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 120 * 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def usd(amount):
    if amount == 0:
        return "0 USD"
    if amount < 0.01:
        return "under 0.01 USD"
    return f"{amount:.2f} USD"


def run_cost(result):
    """result.json cost as plain text: {"time", "compute", "money"}; '-' for each if the experiment has not run.
    compute: the GPU (local or AWS), the API (calls, tokens) or CPU. money by source: API, AWS, local GPU = 0.
    money leads with cost.usd_new, what the run newly spent ("new spend"). cost.usd is API-equivalent (cached answers
    at the price they first cost) and is only ever shown labelled so. Never summed anywhere (CONTRACT, 3 Dec)."""
    if not result:
        return {"time": "-", "compute": "-", "money": "-"}
    cost = result.get("cost", {})
    amount = cost.get("usd") or 0
    fresh = cost.get("usd_new")
    gpu = cost.get("gpu")
    if gpu == LOCAL_GPU:
        compute, money = "RTX 3060, local", "0 USD (local GPU)"
    elif gpu:
        compute, money = f"{gpu}, AWS", f"{usd(amount)} AWS"
    elif cost.get("calls"):
        tokens = (cost.get("input_tokens", 0) + cost.get("output_tokens", 0)) / 1e6
        compute = f'API, {cost["calls"]:,} calls, {tokens:.1f}M tokens'
        equivalent = f"API-equivalent, incl. cached: {usd(amount)}"
        if cost.get("cached_calls"):
            equivalent += f'; {cost["cached_calls"]:,} of {cost["calls"]:,} calls cached'
        if fresh is None:
            money = f"new spend not recorded ({equivalent})"
        else:
            money = f"{usd(fresh)} new spend ({equivalent})"
    else:
        compute, money = "CPU", "no cost"
    return {"time": duration(cost.get("seconds", 0)), "compute": compute, "money": money}


def show(value):
    """A setup value as text: None reads as 'default'; a list or dict as plain words, never Python syntax (Tuna, 3 Dec)."""
    if value is None:
        return "default"
    if isinstance(value, dict):  # {n: 500, draw: 0} -> "500, draw 0": a count needs no name
        return ", ".join(show(v) if k == "n" else f"{k} {show(v)}" for k, v in value.items()) or "none"
    if isinstance(value, (list, tuple)):
        return ", ".join(show(v) for v in value) or "none"
    return str(value)


def change_text(key, old, new):
    """One changed variable as words: 'temperature: 0 → 1', 'labelled 500, draw 0' (dict from default),
    'constraints events prime_day → prime_day_by_category' (only the settings inside that changed)."""
    if isinstance(new, dict) or isinstance(old, dict):
        old_d, new_d = old if isinstance(old, dict) else {}, new if isinstance(new, dict) else {}
        keys = [k for k in {**old_d, **new_d} if old_d.get(k) != new_d.get(k)]
        if not old_d:
            return f"{key} {show({k: new_d[k] for k in keys})}"
        parts = []
        for k in keys:
            name = "" if k == "n" else f"{k} "
            if k in old_d and k in new_d:
                parts.append(f"{name}{show(old_d[k])} → {show(new_d[k])}")
            elif k in new_d:
                parts.append(f"{name}{show(new_d[k])}")
            else:
                parts.append(f"{name}off")
        return f"{key} {', '.join(parts)}"
    return f"{key}: {show(old)} → {show(new)}"


def change_line(changed):
    """All changed variables of one experiment as one line."""
    return "; ".join(change_text(key, old, new) for key, (old, new) in changed.items())


def badge(verdict):
    colour = VERDICT.get(verdict, "")
    text = escape(verdict or "no verdict")
    return f'<span class="badge {colour}"><span class="dot {colour}"></span>{text}</span>'


def experiment_list(experiments, selected):
    """Experiments on the far left, grouped by date (newest on top), with a verdict dot."""
    parts = []
    day = None
    for experiment in experiments:
        name = experiment["name"]
        if name[:10] != day:
            day = name[:10]
            parts.append(f"<h2>{day}</h2>")
        is_root = experiment["plan"]["parent"] is None
        if is_root and experiment["result"]:
            dot = "accent"
        else:
            dot = VERDICT.get(experiment["verdict"], "")
        selected_class = "on" if experiment is selected else ""
        time = f"{name[11:13]}:{name[13:15]}"
        setup = experiment["setup"]
        cost = run_cost(experiment["result"])
        cost_line = f'{cost["time"]} · {cost["money"].split(" (")[0]}' if experiment["result"] else "not run yet"
        parts.append(
            f'<a href="{name}.html" class="{selected_class}">'
            f'<b><span class="dot {dot}"></span> {escape(name[16:])}</b>'
            f'<small>{time} · {" · ".join(escape(str(v)) for v in (setup.get("predictor"), setup.get("persona")) if v)}</small>'
            f'<small class="cost">{escape(cost_line)}</small>'
            "</a>"
        )
    return "".join(parts)


def tabs(experiment, active):
    """The tab row of an experiment page. active: the file suffix of the open tab ('' is the Abstract)."""
    tab_list = [("", "Abstract"), ("-results", "Results"), ("-pipeline", "Pipeline"), ("-code", "Code")]
    if not experiment.get("result"):
        tab_list = [("", "Abstract"), ("-code", "Code")]
    links = ""
    for suffix, label in tab_list:
        selected = "on" if suffix == active else ""
        links += f'<a href="{experiment["name"]}{suffix}.html" class="{selected}">{label}</a>'
    return f'<nav class="tabs">{links}</nav>'


def kpi(title, value, sub="", css_class=""):
    """One big number with a title above and a short line below."""
    return f'<div class="kpi"><h3>{title}</h3><div class="v">{value}</div><div class="f {css_class}">{sub}</div></div>'


def bars(rows, reference=None, scale=None):
    """Horizontal bars. rows: (label, blue value, grey value or None, text on the right).
    reference: dashed line on every row (e.g. the constant).
    scale: value of a full bar (1 for probabilities); default a bit above the largest value, so no bar is ever full."""
    if scale:
        full = scale
    else:
        largest = max([max(blue, grey or 0) for _, blue, grey, _ in rows] + [reference or 0])
        full = 1.15 * largest or 1
    line = ""
    if reference is not None:
        line = f'<b class="ref" style="left:{100 * reference / full:.1f}%"></b>'
    html_rows = ""
    for label, blue, grey, right in rows:
        grey_bar = ""
        if grey is not None:
            grey_bar = f'<i class="g" style="width:{100 * grey / full:.1f}%"></i>'
        html_rows += (
            f'<div class="bar-row"><span>{escape(label)}</span>'
            f'<div class="track">{line}<i style="width:{100 * blue / full:.1f}%"></i>{grey_bar}</div>'
            f"<small>{right}</small></div>"
        )
    return f"<div>{html_rows}</div>"


def intervals(rows, goal=None):
    """Differences with their 95% interval. rows: (label, value, low, high). Zero is the solid line; goal (the change
    the hypothesis predicted) the dashed one. The scale is symmetric around zero."""
    all_values = [abs(v) for _, *values in rows for v in values]
    span = 1.15 * max(all_values + [abs(goal or 0), 1e-9])

    def position(value):  # percent from the left edge
        return 50 + 50 * value / span

    goal_line = ""
    if goal is not None:
        goal_line = f'<b class="ref" style="left:{position(goal):.1f}%"></b>'
    html_rows = ""
    for label, value, low, high in rows:
        left = position(min(low, high))
        width = position(max(low, high)) - left
        html_rows += (
            f'<div class="bar-row"><span>{escape(label)}</span>'
            f'<div class="track ci"><b class="zero"></b>{goal_line}'
            f'<u style="left:{left:.1f}%;width:{width:.1f}%"></u>'
            f'<s style="left:{position(value):.1f}%"></s></div>'
            f"<small>{value:+.4f}</small></div>"
        )
    return f"<div>{html_rows}</div>"


def dots(values, label, low, high):
    """One dot per repeat, drawn on the metric's 95% sampling interval (the line).
    Dots close together = run-to-run noise is small next to sampling uncertainty."""
    left_end = min(low, *values)
    right_end = max(high, *values)

    def position(value):  # percent from the left edge
        return 100 * (value - left_end) / ((right_end - left_end) or 1)

    mean = sum(values) / len(values)
    sd = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
    dot_marks = "".join(f'<s style="left:{position(v):.1f}%"></s>' for v in values)
    return (
        f'<div class="bar-row"><span>{escape(label)}</span>'
        f'<div class="track strip">{dot_marks}</div>'
        f"<small>sd {number(sd, 4)}</small></div>"
    )


def calibration(bins):
    """Square SVG: predicted on x, actual on y; the diagonal is a perfect forecast, dot size is the number of cells."""
    def x(value):
        return 40 + 260 * value

    def y(value):
        return 300 - 260 * value

    most = max(b["n"] for b in bins)
    points = ""
    for b in bins:
        radius = 3 + 9 * (b["n"] / most) ** 0.5
        points += f'<circle class="point" cx="{x(b["predicted"]):.1f}" cy="{y(b["actual"]):.1f}" r="{radius:.1f}"/>'
    axes = (
        '<line class="grid" x1="40" y1="300" x2="300" y2="300"/>'
        '<line class="grid" x1="40" y1="40" x2="40" y2="300"/>'
        '<line class="grid" x1="40" y1="300" x2="300" y2="40"/>'
    )
    labels = (
        '<text class="axis" x="40" y="320">0</text>'
        '<text class="axis" x="300" y="320" text-anchor="end">predicted 1</text>'
        '<text class="axis" x="34" y="48" text-anchor="end">1</text>'
        '<text class="axis" x="46" y="30">actual</text>'
    )
    return (
        '<div class="chart square"><svg viewBox="0 0 320 340" role="img" aria-label="Calibration">'
        f"{axes}{points}{labels}</svg></div>"
    )


def chart(title, inner, how_to_read):
    """One chart section: title, chart, and one 'how to read' sentence below."""
    return f'<section class="panel"><h2>{title}</h2>{inner}<p class="note">{how_to_read}</p></section>'


def lines(series, labels):
    """Lines over the same x positions (e.g. weekly totals). series: (css class, name, values); labels: x texts (every
    other one is drawn). The y axis starts near the smallest value, so small differences show; its ends are labelled."""
    left, right, top, bottom = 72, 590, 20, 190
    values = [v for _, _, vs in series for v in vs]
    low, high = min(values) * 0.95, max(values) * 1.03
    x = lambda i: left + i * (right - left) / max(len(labels) - 1, 1)
    y = lambda v: bottom - (bottom - top) * (v - low) / (high - low)
    body = f'<line class="grid" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"/>'
    body += "".join(f'<text class="axis" x="{left - 10}" y="{y(v) + shift:.1f}" text-anchor="end">{v:,.0f}</text>'
                    for v, shift in [(low, -4), (high, 10)])  # inside the plot height, clear of the dates
    for i, text in enumerate(labels):
        if i % 2 == 0:
            body += f'<text class="axis" x="{x(i):.1f}" y="{bottom + 18}" text-anchor="middle">{escape(text)}</text>'
    for css_class, _, vs in series:
        points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vs))
        body += f'<polyline class="line {css_class}" points="{points}"/>'
    key = "".join(f'<span><span class="swatch {c}"></span> {escape(name)}</span>' for c, name, _ in series)
    return (f'<div class="chart lines"><svg viewBox="0 0 600 220" role="img" aria-label="Lines">{body}</svg>'
            f'<p class="note legend">{key}</p></div>')


def histogram(shares, ticks, marker=None, marker_text="", before=None):
    """Vertical bars over an axis from 0 to 1: shares[i] is the share of values in bin i (equal-width bins).
    ticks: (position 0..1, text) under the axis. marker: a dashed line at that position, e.g. the real rate.
    before: an earlier set of shares drawn as grey outlines behind (e.g. answers before calibration)."""
    left, right, top, bottom = 40, 590, 24, 190
    tallest = max(shares + (before or []) + [1e-9])
    step = (right - left) / len(shares)

    def columns(values, css_class):
        drawn = ""
        for i, share in enumerate(values):
            height = (bottom - top) * share / tallest
            drawn += (f'<rect class="{css_class}" x="{left + i * step + 1:.1f}" y="{bottom - height:.1f}" '
                      f'width="{step - 2:.1f}" height="{height:.1f}"/>')
        return drawn

    body = f'<line class="grid" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"/>'
    if before:
        body += columns(before, "before")
    body += columns(shares, "bar")
    for position, text in ticks:
        body += f'<text class="axis" x="{left + position * (right - left):.1f}" y="{bottom + 18}" text-anchor="middle">{text}</text>'
    if marker is not None:
        x = left + marker * (right - left)
        body += (f'<line class="marker" x1="{x:.1f}" y1="{top - 8}" x2="{x:.1f}" y2="{bottom}"/>'
                 f'<text class="axis mark" x="{x + 6:.1f}" y="{top}">{escape(marker_text)}</text>')
    return f'<div class="chart histogram"><svg viewBox="0 0 600 220" role="img" aria-label="Histogram">{body}</svg></div>'

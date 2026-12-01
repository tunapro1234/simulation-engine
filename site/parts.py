"""Site pieces: the page shell (main header with search, experiment list, tabs) and small charts drawn on the server
(HTML bars, interval rows, repeat dots, calibration SVG).
Input: ready HTML pieces and numbers. Output: HTML text. Used by site/build.py and pages.py.
The only JavaScript is search.js (the search box) and vim.js (the Code tab)."""
import html

MENU = [
    ("index.html", "Home"),
    ("experiments.html", "Experiments"),
    ("methods.html", "Methods"),
    ("data.html", "Data"),
    ("world.html", "World"),
]
VERDICT = {"held": "good", "failed": "bad", "inconclusive": "warn", "root": "accent"}  # verdict -> css colour class


def escape(text):
    """Text made safe to put inside HTML."""
    return html.escape(text)


def number(value, digits=3):
    return f"{value:.{digits}f}"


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
    top = f'<header class="top">{brand}{search}<nav class="menu">{menu}</nav></header>'
    body_html = f'<body>{top}<main>{inner}</main><script src="search.js"></script></body>'
    return f'<!doctype html><html lang="en"><head>{head}</head>{body_html}</html>'


def show(value):
    """A setup value as text: None reads as 'default'."""
    if value is None:
        return "default"
    return str(value)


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
        parts.append(
            f'<a href="{name}.html" class="{selected_class}">'
            f'<b><span class="dot {dot}"></span> {escape(name[16:])}</b>'
            f'<small>{time} · {escape(setup["predictor"])} · {escape(setup["persona"])}</small>'
            "</a>"
        )
    return "".join(parts)


def tabs(experiment, active):
    """The tab row of an experiment page. active: the file suffix of the open tab ('' is the Abstract)."""
    tab_list = [("", "Abstract"), ("-results", "Results"), ("-code", "Code")]
    if experiment.get("prompts"):
        tab_list.append(("-prompts", "Prompts"))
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


def code_block(path, text):
    """One source file, folded; the summary shows its path and the first line of its docstring."""
    first_line = ""
    if text.count('"""') >= 2:
        first_line = text.split('"""')[1].split("\n")[0]
    return (
        f"<details><summary><code>{escape(path)}</code> {escape(first_line)}</summary>"
        f'<div class="body code"><pre>{escape(text)}</pre></div></details>'
    )

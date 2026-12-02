"""The two drawn graphs of the site, as inline SVG made on the server: the experiment tree (home page) and the world
model.
tree(experiments): one box per experiment, left to right from the root; the changed variables sit on top of each box,
the box colour is the verdict.
world(graph): model/world/graph.json in layers (causes left, effects right); solid = implemented, dashed = planned,
colour = source."""
from html import escape

from parts import run_cost

# verdict -> css class
COLOUR = {"root": "accent", "held": "good", "failed": "bad", "inconclusive": "warn", None: "idle"}
# when an experiment changed several variables, the first of these names the edge
PRIORITY = ["predictor", "persona", "data", "constraints", "model", "cutoff", "sample", "repeats"]
SOURCE = {"from data": "good", "assumption": "warn", "model": "accent"}  # world node source -> css class


def box(x, y, width, height, css_class, lines, href=None, dashed=False, tip="", tail=""):
    """A rounded box with up to three text lines (first bold); a link if href is given.
    tail: ready SVG (a coloured <tspan>) added at the end of the last line."""
    first_baseline = y + height / 2 + 5 - 9 * (len(lines) - 1)  # lines centred vertically
    text = ""
    for i, line in enumerate(lines):
        weight = "b" if i == 0 else "m"
        end = tail if i == len(lines) - 1 else ""
        text += f'<text x="{x + 12}" y="{first_baseline + 18 * i:.0f}" class="{weight}">{escape(line)}{end}</text>'
    plan = " plan" if dashed else ""
    group = (
        f'<g class="node {css_class}{plan}"><title>{escape(tip)}</title>'
        f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="7"/>{text}</g>'
    )
    if href:
        return f'<a href="{href}">{group}</a>'
    return group


def curve(x1, y1, x2, y2, css_class=""):
    """A left-to-right S curve from (x1, y1) to (x2, y2)."""
    middle = (x1 + x2) / 2
    return f'<path class="edge {css_class}" d="M{x1},{y1} C{middle},{y1} {middle},{y2} {x2},{y2}"/>'


def svg(width, height, body, label, css_class=""):
    """The SVG frame, with the arrowhead marker. On narrow screens it keeps a minimum width and scrolls sideways."""
    arrow = (
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        '<path d="M0,0 L10,5 L0,10 z" class="tip"/></marker></defs>'
    )
    return (
        f'<div class="graph {css_class}">'
        f'<svg viewBox="0 0 {width} {height}" style="min-width:{min(width, 720)}px" role="img" aria-label="{label}">'
        f"{arrow}{body}</svg></div>"
    )


def edge_label(changed):
    """The text above a box: the most important changed variable and its new value, plus '+N' for the others."""
    if not changed:
        return "no change"
    def importance(key):  # lower is more important; variables not in PRIORITY come last
        if key in PRIORITY:
            return PRIORITY.index(key)
        return len(PRIORITY)

    first = sorted(changed, key=importance)[0]
    old_value, new_value = changed[first]
    if isinstance(new_value, dict):  # e.g. constraints: name the setting that changed, not the whole dict
        old_value = old_value if isinstance(old_value, dict) else {}
        keys = [k for k in new_value if new_value[k] != old_value.get(k)] or [k for k in old_value if k not in new_value]
        if keys:
            first, new_value = keys[0], new_value.get(keys[0], "off")
    label = f"{first}: {new_value}"[:30]
    if len(changed) > 1:
        label += f" +{len(changed) - 1}"
    return label


def main_metric(d):
    """The metric a tree box shows: the plan's own when it is one of these (all lower is better, e.g. the World tree's
    weekly_error), else Brier."""
    metric = d["plan"].get("hypothesis", {}).get("metric")
    return metric if metric in ("share_error", "weekly_error", "pd_mix_error") and metric in (d["result"] or {}) else "brier"


def change_vs_parent(d):
    """Arrow and size of the main metric's change against the parent, coloured by whether it got better (lower) or worse.
    The verdict colour says whether the hypothesis held; this says which way the score moved."""
    result = d["result"]
    if not result or not result.get("vs_parent") or main_metric(d) not in result["vs_parent"]:
        return ""
    change = result["vs_parent"][main_metric(d)]["value"]  # this minus parent
    if change > 0:
        return f'<tspan class="worse"> ↑ {change:.3f}</tspan>'
    if change < 0:
        return f'<tspan class="better"> ↓ {-change:.3f}</tspan>'
    return ' <tspan>= parent</tspan>'


def tooltip(d):
    """Shown on hover over a tree box: the question, then duration, compute and cost."""
    spent = run_cost(d["result"])
    question = d["plan"].get("question", "")
    if not d["result"]:
        return question
    return f'{question}\n{spent["time"]} · {spent["compute"]} · {spent["money"]}'


def tree(experiments, main_number):
    """experiments: dicts with name, plan, result, verdict, changed. main_number(d) -> short text shown in the box."""
    names = {d["name"] for d in experiments}
    children = {}  # parent name (None for a root) -> child experiments, oldest first
    for d in sorted(experiments, key=lambda d: d["name"]):
        parent = d["plan"]["parent"] if d["plan"]["parent"] in names else None
        children.setdefault(parent, []).append(d)

    position = {}  # name -> (depth, row)
    next_free_row = 0

    def place(d, depth):
        """Leaves take the next free row; a parent sits in the middle of its children. Returns the row."""
        nonlocal next_free_row
        child_rows = [place(child, depth + 1) for child in children.get(d["name"], [])]
        if child_rows:
            row = (child_rows[0] + child_rows[-1]) / 2
        else:
            row = next_free_row
            next_free_row += 1
        position[d["name"]] = (depth, row)
        return row

    for root in children.get(None, []):
        place(root, 0)

    BOX_W, BOX_H, COLUMN, ROW = 230, 58, 300, 92
    xy = {name: (16 + depth * COLUMN, 34 + row * ROW) for name, (depth, row) in position.items()}
    body = ""
    for d in experiments:
        parent = d["plan"]["parent"]
        if parent in xy:
            parent_x, parent_y = xy[parent]
            x, y = xy[d["name"]]
            body += curve(parent_x + BOX_W, parent_y + BOX_H / 2, x, y + BOX_H / 2)
            # the change sits on top of the box it led to
            body += f'<text x="{x + 2}" y="{y - 8}" class="label">{escape(edge_label(d["changed"]))}</text>'
    for d in experiments:
        x, y = xy[d["name"]]
        if d.get("other_tree") or not d["result"]:  # other_tree: a parent from another tree, grey
            state = None
        elif d["plan"]["parent"] is None:
            state = "root"
        else:
            state = d["verdict"]
        lines = [d["name"][16:][:30], main_number(d)]
        css = COLOUR[state] + (" other" if d.get("other_tree") else "")
        body += box(x, y, BOX_W, BOX_H, css, lines, href=f'{d["name"]}.html', dashed=not d["result"],
                    tip=tooltip(d), tail=change_vs_parent(d))
    deepest = max((depth for depth, _ in position.values()), default=0)
    width = 32 + deepest * COLUMN + BOX_W
    height = 50 + next_free_row * ROW - (ROW - BOX_H)
    return svg(width, height, body, "Experiment tree")


def order(nodes, edges):
    """Left-to-right order that breaks loops sensibly (greedy feedback arc set, Eades et al. 1993): sinks go right,
    sources go left; inside a loop the most upstream node (most outgoing minus incoming edges, then first in the file)
    goes first. Returns {node: position}."""
    node_list = list(nodes)

    def incoming(v, among):
        return sum(a in among for a, b in edges if b == v)

    def outgoing(v, among):
        return sum(b in among for a, b in edges if a == v)

    def upstream_score(v):
        return (outgoing(v, nodes) - incoming(v, nodes), -node_list.index(v))

    left, right, rest = [], [], list(nodes)
    while rest:
        sinks = [v for v in rest if not outgoing(v, rest)]
        sources = [v for v in rest if not incoming(v, rest)]
        if sinks:
            right[:0] = sinks
        elif sources:
            left += sources
        else:
            left.append(max(rest, key=upstream_score))
        rest = [v for v in rest if v not in left + right]
    return {v: i for i, v in enumerate(left + right)}


def world_layers(nodes, edges, back):
    """Column of each node: longest path from the sources, ignoring the loop edges (back);
    then a pure cause moves right before the first thing it affects, so its edge stays short."""
    rank = order(nodes, edges)
    forward = [(a, b) for a, b in edges if (a, b) not in back]
    layer = {v: 0 for v in nodes}
    for v in sorted(nodes, key=rank.get):
        for a, b in forward:
            if a == v:
                layer[b] = max(layer[b], layer[a] + 1)
    for v in nodes:
        has_cause = any(b == v for a, b in forward)
        if not has_cause:
            effect_layers = [layer[b] - 1 for a, b in forward if a == v]
            layer[v] = min(effect_layers or [0])
    return layer


def world_columns(nodes, edges, back, layer):
    """Nodes per column, top to bottom. Within a column a node sits next to its causes (mean row of its predecessors)
    to cut crossings; the target of a loop goes to the bottom, next to the loop line."""
    columns = {}
    for v in nodes:
        columns.setdefault(layer[v], []).append(v)
    row = {}
    for c in sorted(columns):
        def sort_key(v):
            is_loop_target = any(b == v for a, b in back)
            cause_rows = [row[a] for a, b in edges if b == v and a in row]
            return (is_loop_target, sum(cause_rows) / max(1, len(cause_rows)))

        columns[c].sort(key=sort_key)
        for i, v in enumerate(columns[c]):
            row[v] = i
    return columns


def world(graph):
    nodes = {n["id"]: n for n in graph["nodes"]}
    edges = [tuple(x) for x in graph["edges"]]
    rank = order(nodes, edges)
    back = {(a, b) for a, b in edges if rank[a] > rank[b]}  # feedback loops, drawn under the graph
    layer = world_layers(nodes, edges, back)
    columns = world_columns(nodes, edges, back, layer)

    BOX_W, BOX_H, COLUMN, ROW = 172, 50, 214, 72
    tallest = max(map(len, columns.values()))
    xy = {}
    for c, column in columns.items():
        offset = (tallest - len(column)) * ROW / 2  # shorter columns are centred
        for i, v in enumerate(column):
            xy[v] = (16 + c * COLUMN, 40 + offset + i * ROW)
    bottom = 40 + tallest * ROW

    body = ""
    for a, b in edges:
        (x1, y1), (x2, y2) = xy[a], xy[b]
        start_mid, end_mid = x1 + BOX_W / 2, x2 + BOX_W / 2
        if (a, b) in back:  # feedback loop: drawn under the graph, right to left
            path = (f"M{start_mid},{y1 + BOX_H} C{start_mid},{bottom + 30} {end_mid},{bottom + 30} "
                    f"{end_mid},{y2 + BOX_H}")
            body += f'<path class="edge back" d="{path}" marker-end="url(#arrow)"/>'
        elif layer[b] - layer[a] > 1:  # skips a column: arcs over the top instead of hiding behind boxes
            path = f"M{start_mid},{y1} C{start_mid},{-30} {end_mid},{-30} {end_mid},{y2}"
            body += f'<path class="edge" d="{path}" marker-end="url(#arrow)"/>'
        else:
            line = curve(x1 + BOX_W, y1 + BOX_H / 2, x2, y2 + BOX_H / 2)
            body += line.replace("/>", ' marker-end="url(#arrow)"/>')
    for v, n in nodes.items():
        x, y = xy[v]
        body += box(x, y, BOX_W, BOX_H, SOURCE.get(n["source"], "idle"), [n["label"]],
                    dashed=n["status"] != "implemented", tip=n.get("note", ""))
    width = 32 + max(columns) * COLUMN + BOX_W
    return svg(width, bottom + 40, body, "World model graph", "world")

"""The two drawn graphs of the site, as inline SVG made on the server: the experiment tree (home page) and the world model.
tree(experiments): one box per experiment, left to right from the root; the changed variables sit on top of each box, the box colour the verdict.
world(graph): model/world/graph.json in layers (causes left, effects right); solid = implemented, dashed = planned, colour = source."""
from html import escape as e

COLOUR = {"root": "accent", "held": "good", "failed": "bad", "inconclusive": "warn", None: "idle"}  # verdict -> css class
PRIORITY = ["predictor", "persona", "data", "constraints", "model", "cutoff", "sample", "repeats"]  # which change names the edge
SOURCE = {"from data": "good", "assumption": "warn", "model": "accent"}


def box(x, y, w, h, cls, lines, href=None, dashed=False, tip=""):
    """A rounded box with up to three text lines (first bold); a link if href is given."""
    top = y + h / 2 + 5 - 9 * (len(lines) - 1)  # lines centred vertically
    t = "".join(f'<text x="{x + 12}" y="{top + 18 * i:.0f}" class="{"b" if i == 0 else "m"}">{e(s)}</text>' for i, s in enumerate(lines))
    g = f'<g class="node {cls}{" plan" if dashed else ""}"><title>{e(tip)}</title><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7"/>{t}</g>'
    return f'<a href="{href}">{g}</a>' if href else g


def curve(x1, y1, x2, y2, cls=""):
    m = (x1 + x2) / 2
    return f'<path class="edge {cls}" d="M{x1},{y1} C{m},{y1} {m},{y2} {x2},{y2}"/>'


def svg(width, height, body, label, cls=""):
    return (f'<div class="graph {cls}"><svg viewBox="0 0 {width} {height}" style="min-width:{min(width, 720)}px" role="img" aria-label="{label}">'
            '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" class="tip"/></marker></defs>{body}</svg></div>')


def tree(experiments, main_number):
    """experiments: dicts with name, plan, result, verdict, changed. main_number(d) -> short text shown in the box."""
    names = {d["name"] for d in experiments}
    kids = {}
    for d in sorted(experiments, key=lambda d: d["name"]):
        kids.setdefault(d["plan"]["parent"] if d["plan"]["parent"] in names else None, []).append(d)
    pos, rows = {}, [0]

    def place(d, depth):  # leaves take the next row; a parent sits in the middle of its children
        ys = [place(c, depth + 1) for c in kids.get(d["name"], [])]
        y = (ys[0] + ys[-1]) / 2 if ys else rows[0]
        rows[0] += not ys
        pos[d["name"]] = (depth, y)
        return y

    for root in kids.get(None, []):
        place(root, 0)
    W, H, COL, ROW = 230, 58, 300, 92
    xy = {k: (16 + d * COL, 34 + y * ROW) for k, (d, y) in pos.items()}
    body = ""
    for d in experiments:
        if d["plan"]["parent"] in xy:
            (px, py), (x, y) = xy[d["plan"]["parent"]], xy[d["name"]]
            body += curve(px + W, py + H / 2, x, y + H / 2)
            keys = sorted(d["changed"], key=lambda k: PRIORITY.index(k) if k in PRIORITY else len(PRIORITY))
            first = (keys[0], d["changed"][keys[0]]) if keys else None
            label = f"{first[0]}: {first[1][1]}"[:30] + (f" +{len(d['changed']) - 1}" if len(d["changed"]) > 1 else "") if first else "no change"
            body += f'<text x="{x + 2}" y="{y - 8}" class="label">{e(label)}</text>'  # the change sits on top of the box it led to
    for d in experiments:
        x, y = xy[d["name"]]
        state = "root" if d["plan"]["parent"] is None and d["result"] else d["verdict"] if d["result"] else None
        body += box(x, y, W, H, COLOUR[state], [d["name"][16:][:30], main_number(d)], href=f'{d["name"]}.html', dashed=not d["result"],
                    tip=d["plan"].get("question", ""))
    width = 32 + max((p[0] for p in pos.values()), default=0) * COL + W
    return svg(width, 50 + rows[0] * ROW - (ROW - H), body, "Experiment tree")


def order(nodes, edges):
    """Left-to-right order that breaks loops sensibly (greedy feedback arc set, Eades et al. 1993): sinks go right, sources go left;
    inside a loop the most upstream node (most outgoing minus incoming edges, then first in the file) goes first."""
    left, right, rest = [], [], list(nodes)
    ins = lambda v, among: sum(a in among for a, b in edges if b == v)
    outs = lambda v, among: sum(b in among for a, b in edges if a == v)
    while rest:
        if sinks := [v for v in rest if not outs(v, rest)]:
            right[:0] = sinks
        elif sources := [v for v in rest if not ins(v, rest)]:
            left += sources
        else:
            left.append(max(rest, key=lambda v: (outs(v, nodes) - ins(v, nodes), -list(nodes).index(v))))
        rest = [v for v in rest if v not in left + right]
    return {v: i for i, v in enumerate(left + right)}


def world(graph):
    nodes, edges = {n["id"]: n for n in graph["nodes"]}, [tuple(x) for x in graph["edges"]]
    rank = order(nodes, edges)
    back = {(a, b) for a, b in edges if rank[a] > rank[b]}  # feedback loops, drawn under the graph
    layer = {v: 0 for v in nodes}
    for v in sorted(nodes, key=rank.get):  # longest path from the sources
        for a, b in edges:
            if a == v and (a, b) not in back:
                layer[b] = max(layer[b], layer[a] + 1)
    for v in nodes:  # a pure cause sits right before the first thing it affects, so its edge stays short
        if not any(b == v and (a, b) not in back for a, b in edges):
            layer[v] = min([layer[b] - 1 for a, b in edges if a == v and (a, b) not in back] or [0])
    columns = {}
    for v in nodes:
        columns.setdefault(layer[v], []).append(v)
    row = {}
    for c in sorted(columns):  # within a column, sit next to your causes (mean row of predecessors) to cut crossings
        columns[c].sort(key=lambda v: (any(b == v for a, b in back),  # a loop's target goes to the bottom, next to the loop line
                                        sum(row[a] for a, b in edges if b == v and a in row) / max(1, sum(b == v and a in row for a, b in edges))))
        row |= {v: i for i, v in enumerate(columns[c])}
    W, H, COL, ROW = 158, 40, 196, 60
    tall = max(map(len, columns.values()))
    xy = {v: (16 + c * COL, 40 + (tall - len(vs)) * ROW / 2 + i * ROW) for c, vs in columns.items() for i, v in enumerate(vs)}
    bottom = 40 + tall * ROW
    body = ""
    for a, b in edges:
        (x1, y1), (x2, y2) = xy[a], xy[b]
        if (a, b) in back:  # feedback loop: drawn under the graph, right to left
            body += f'<path class="edge back" d="M{x1 + W / 2},{y1 + H} C{x1 + W / 2},{bottom + 30} {x2 + W / 2},{bottom + 30} {x2 + W / 2},{y2 + H}" marker-end="url(#arrow)"/>'
        elif layer[b] - layer[a] > 1:  # skips a column: arcs over the top instead of hiding behind boxes
            body += f'<path class="edge" d="M{x1 + W / 2},{y1} C{x1 + W / 2},{-30} {x2 + W / 2},{-30} {x2 + W / 2},{y2}" marker-end="url(#arrow)"/>'
        else:
            body += curve(x1 + W, y1 + H / 2, x2, y2 + H / 2).replace("/>", ' marker-end="url(#arrow)"/>')
    for v, n in nodes.items():
        body += box(*xy[v], W, H, SOURCE.get(n["source"], "idle"), [n["label"]], dashed=n["status"] != "implemented", tip=n.get("note", ""))
    return svg(32 + max(columns) * COL + W, bottom + 40, body, "World model graph", "world")

"""Planes (CONTRACT "Planes", Tuna 3 Dec; a proposed cut): each objective is its own tree with its own data, truth,
metric and base. This file draws the plane strip on top of each tree page (question, then data -> truth -> metric ->
base as four boxes) and planes.html: every plane as a card, the methods x planes table, the closed planes in one list.
In: site/trees.json (via build.TREES), model/methods.json (entries of kind "method": "tried" and "not_possible" per
plane), the plans' "method" field. Out: strip(), page()."""
from parts import escape

STEPS = [("Data", "data_text"), ("Truth", "truth"), ("Metric", "metric_text"), ("Base", "base")]
STATUS = {"active": "active", "proposed": "proposed", "later": "later"}  # not "running": runs can be stopped
ORDER = {"held": 0, "inconclusive": 1, "failed": 2}  # the best verdict colours a tried cell
COLOUR = {"held": "good", "failed": "bad", "inconclusive": "warn"}


def strip(plane):
    """The question, then the four boxes. Planes without the fields show nothing."""
    if not plane.get("question"):
        return ""
    boxes = "".join(f'<li><small>{label}</small><span>{escape(plane[key])}</span></li>'
                    for label, key in STEPS if plane.get(key))
    note = f'<p class="note goal">{escape(plane["note"])}</p>' if plane.get("note") else ""
    return f'<p class="plane-q">{escape(plane["question"])}</p><ol class="plane">{boxes}</ol>{note}'


def per_plane(value, key):
    """A method's "tried" or "not_possible" for one plane, whatever its shape: {plane: x} or [plane, ...]."""
    if isinstance(value, dict):
        return value.get(key)
    if isinstance(value, list):
        return True if key in value else None
    return None


def tried_cell(found, by_name):
    """found: a verdict, an experiment name, {experiment, vs}, or a list of these.
    -> (css colour, word, link or None, vs note or None)."""
    items = found if isinstance(found, list) else [found]
    verdicts, link, vs = [], None, None
    for item in items:
        if isinstance(item, dict):
            vs = vs or item.get("vs")
            item = item.get("experiment") or item.get("name") or item.get("verdict")
        item = str(item)
        if item in by_name:
            link = link or f"{item}.html"
            verdicts.append(by_name[item]["verdict"])
        elif item in ORDER:
            verdicts.append(item)
    known = sorted((v for v in verdicts if v in ORDER), key=ORDER.get)
    best = known[0] if known else None
    return COLOUR.get(best, "accent"), best or "tried", link, vs


def reason_of(value, reasons):
    """A not_possible / after_base entry -> (key, text). Shapes: "text", "reason-key" (looked up in the reasons
    entries of methods.json), {"reason": key, "text"/"why": ...}."""
    if isinstance(value, dict):
        key = value.get("reason") or value.get("key") or value.get("why") or value.get("text") or ""
        return key, reasons.get(key) or value.get("text") or value.get("why") or key
    value = value if isinstance(value, str) else ""
    return value, reasons.get(value, value)


def table(methods, planes, experiments, by_name, tree_of):
    """A to-do grid (Tuna: every method on every plane). Rows = methods (kind "method"), then the guards (kind "guard");
    columns = planes. A cell is tried (verdict colour, the "vs" note, link to the run) / planned (link to the plan) /
    after the base (after_base, its why in the cell) / not possible (not_possible: a reason key, numbered once per
    reason in one short list under the table) / open: no plan yet."""
    rows = [m for m in methods if m.get("kind") == "method"]
    guards = [m for m in methods if m.get("kind") == "guard"]  # under the methods, after a heading row
    reasons = {}
    for m in methods:  # a reason key's text: entries of kind "reason", or a "reasons" map on any entry
        if m.get("kind") in ("reason", "reasons") and m.get("name") and m.get("text"):
            reasons[m["name"]] = m.get("text") or m.get("title") or m["name"]
        if isinstance(m.get("reasons"), dict):
            reasons.update(m["reasons"])
    if not rows:
        return '<p class="empty">The method list for the planes is not in yet.</p>'
    plans = {}
    for d in experiments:
        method = d["plan"].get("method")
        if method:
            plans.setdefault((method, tree_of(d, by_name)), []).append(d)
    notes, body = [], []

    def ref(key, text, kind):
        if (key, text) not in notes:  # the same reason in two cells: one note
            notes.append((key, text))
        n = notes.index((key, text)) + 1
        return (f'<td class="{kind}" title="{escape(text)}">not possible '
                f'<a href="#why-{n}" class="ref">{n}</a></td>')

    for m in rows + guards:
        if guards and m is guards[0]:
            body.append(f'<tr class="sep"><th colspan="{len(planes) + 1}">Guards before a plane\'s first paid run</th></tr>')
        cells = ""
        for key in planes:
            found = per_plane(m.get("tried"), key)
            mine = plans.get((m["name"], key), [])
            run = [d for d in mine if d["result"]]
            waiting = [d for d in mine if not d["result"]]
            if found or run:
                colour, word, link, vs = tried_cell((found if isinstance(found, list) else [found] if found else [])
                                                    + [d["name"] for d in run], by_name)
                vs = vs or per_plane(m.get("vs"), key)
                vs = f'<small class="vs">{escape(vs)}</small>' if isinstance(vs, str) and vs else ""
                text = f'<span class="dot {colour}"></span> {word}'
                cells += (f'<td class="tried"><a href="{link}">{text}</a>{vs}</td>' if link
                          else f'<td class="tried">{text}{vs}</td>')
            elif waiting:
                cells += f'<td><a href="{waiting[0]["name"]}.html"><span class="dot plan"></span> planned</a></td>'
            elif per_plane(m.get("after_base"), key):  # one why per cell: it sits in the cell, not in the numbered list
                why_here = reason_of(per_plane(m.get("after_base"), key), reasons)[1]
                cells += f'<td class="after">after the base<small class="vs">{escape(why_here)}</small></td>'

            elif per_plane(m.get("not_possible"), key):
                cells += ref(*reason_of(per_plane(m.get("not_possible"), key), reasons), "no")
            else:
                cells += '<td class="none">open</td>'
        idea = escape(m.get("idea", ""))
        body.append(f'<tr><th title="{idea}">{escape(m.get("title") or m["name"])}</th>{cells}</tr>')
    head = "".join(f"<th>{escape(p['name'])}</th>" for p in planes.values())
    why = "".join(f'<li id="why-{i}">{escape(text) or "no reason given"}</li>' for i, (_, text) in enumerate(notes, 1))
    why = f'<ol class="why">{why}</ol>' if why else ""
    return (f'<div class="mxp"><table><thead><tr><th>Method</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
            f'<p class="note legend"><span><span class="dot good"></span> tried, held</span>'
            f'<span><span class="dot bad"></span> tried, failed</span><span><span class="dot warn"></span> inconclusive</span>'
            f'<span><span class="dot plan"></span> planned</span><span>after the base: once the plane\'s base has run (why in the cell)</span>'
            f'<span>not possible: the numbered reason below</span><span>open: no plan yet</span></p>'
            f"{why}")


def card(plane, members):
    run = sum(1 for d in members if d["result"] and not d.get("other_tree"))  # as Home's "Experiments run"
    waiting = sum(1 for d in members if not d["result"] and not d.get("other_tree"))
    status = plane.get("status", "active")
    count = f"{run} run, {waiting} planned" if run or waiting else "no plans yet"
    return (f'<a href="{plane["page"]}" class="{status}"><span class="chip {status}">{STATUS.get(status, status)}</span>'
            f'<b>{escape(plane["name"])}</b><small>{escape(plane.get("question", ""))}</small>'
            f'<small class="count">{count}</small></a>')


def page(trees, members_of, methods, experiments, by_name, tree_of):
    planes = {k: t for k, t in trees.items() if t.get("page")}
    closed = [t for t in trees.values() if t.get("status") == "closed"]
    cards = "".join(card(t, members_of(k)) for k, t in planes.items())
    shut = "".join(f'<li><b>{escape(t["name"])}</b> <span class="note">{escape(t.get("goal", ""))}</span></li>'
                   for t in closed)
    return (
        '<section class="head"><h1>Planes</h1>'
        '<p class="sub">Each objective is its own tree: its own data, truth, metric and base. '
        'The table below is a to-do grid: every method on every plane, until it is tried or cannot be.</p>'
        '<p class="note">A proposed cut: no run starts in a proposed plane until it is agreed.</p></section>'
        f'<section class="planes">{cards}</section>'
        '<section class="panel"><h2>Methods x planes</h2>'
        f'{table(methods, planes, experiments, by_name, tree_of)}</section>'
        + (f'<section class="panel"><h2>Listed and closed</h2><ul class="closed">{shut}</ul></section>' if shut else "")
    )

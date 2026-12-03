"""Planes (CONTRACT "Planes", Tuna 3 Dec; a proposed cut): each objective is its own tree with its own data, truth,
metric and base. This file draws the plane strip on top of each tree page (question, then data -> truth -> metric ->
base as four boxes) and planes.html: every plane as a card, the methods x planes table, the closed planes in one list.
In: site/trees.json (via build.TREES), model/methods.json (entries of kind "method": "tried" and "not_possible" per
plane), the plans' "method" field. Out: strip(), page()."""
from parts import escape

STEPS = [("Data", "data_text"), ("Truth", "truth"), ("Metric", "metric_text"), ("Base", "base")]
STATUS = {"active": "running", "proposed": "proposed", "later": "later"}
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
    """found: a verdict, an experiment name, or a list of either. -> (css colour, word, link or None)."""
    items = found if isinstance(found, list) else [found]
    verdicts, link = [], None
    for item in items:
        if isinstance(item, dict):
            item = item.get("experiment") or item.get("name") or item.get("verdict")
        item = str(item)
        if item in by_name:
            link = link or f"{item}.html"
            verdicts.append(by_name[item]["verdict"])
        elif item in ORDER:
            verdicts.append(item)
    known = sorted((v for v in verdicts if v in ORDER), key=ORDER.get)
    best = known[0] if known else None
    return COLOUR.get(best, "accent"), best or "tried", link


def table(methods, planes, experiments, by_name, tree_of):
    """Rows = methods (kind "method"), then the guards (kind "guard"), columns = planes. tried (verdict colour) / planned (a plan names the method) /
    not possible (reason as a numbered note under the table, readable on a phone) / blank."""
    rows = [m for m in methods if m.get("kind") == "method"]
    guards = [m for m in methods if m.get("kind") == "guard"]  # under the methods, after a heading row
    if not rows:
        return '<p class="empty">The method list for the planes is not in yet.</p>'
    plans = {}
    for d in experiments:
        method = d["plan"].get("method")
        if method:
            plans.setdefault((method, tree_of(d, by_name)), []).append(d)
    notes, body = [], ""
    for m in rows + guards:
        if guards and m is guards[0]:
            body += f'<tr class="sep"><th colspan="{len(planes) + 1}">Guards before a plane\'s first paid run</th></tr>'
        cells = ""
        for key in planes:
            found = per_plane(m.get("tried"), key)
            run = [d for d in plans.get((m["name"], key), []) if d["result"]]
            waiting = [d for d in plans.get((m["name"], key), []) if not d["result"]]
            reason = per_plane(m.get("not_possible"), key)
            if found or run:
                colour, word, link = tried_cell((found if isinstance(found, list) else [found] if found else [])
                                                + [d["name"] for d in run], by_name)
                text = f'<span class="dot {colour}"></span> {word}'
                cells += f'<td><a href="{link}">{text}</a></td>' if link else f"<td>{text}</td>"
            elif waiting:
                cells += f'<td><a href="{waiting[0]["name"]}.html"><span class="dot plan"></span> planned</a></td>'
            elif reason:
                reason = reason if isinstance(reason, str) else ""
                if reason not in notes:  # the same reason in two cells: one note
                    notes.append(reason)
                n = notes.index(reason) + 1
                cells += (f'<td class="no" title="{escape(reason)}">not possible '
                          f'<a href="#why-{n}" class="ref">{n}</a></td>')
            else:
                cells += '<td class="none">-</td>'
        idea = escape(m.get("idea", ""))
        body += f'<tr><th title="{idea}">{escape(m.get("title") or m["name"])}</th>{cells}</tr>'
    head = "".join(f"<th>{escape(p['name'])}</th>" for p in planes.values())
    why = "".join(f'<li id="why-{i}">{escape(text) or "no reason given"}</li>' for i, text in enumerate(notes, 1))
    why = f'<ol class="why">{why}</ol>' if why else ""
    return (f'<div class="mxp"><table><thead><tr><th>Method</th>{head}</tr></thead><tbody>{body}</tbody></table></div>'
            f'<p class="note legend"><span><span class="dot good"></span> tried, held</span>'
            f'<span><span class="dot bad"></span> tried, failed</span><span><span class="dot warn"></span> inconclusive</span>'
            f'<span><span class="dot plan"></span> planned</span><span>not possible: the numbered reason below</span></p>'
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
        'A method is tried on every plane where the data allows.</p>'
        '<p class="note">A proposed cut: no run starts in a proposed plane until it is agreed.</p></section>'
        f'<section class="planes">{cards}</section>'
        '<section class="panel"><h2>Methods x planes</h2>'
        f'{table(methods, planes, experiments, by_name, tree_of)}</section>'
        + (f'<section class="panel"><h2>Listed and closed</h2><ul class="closed">{shut}</ul></section>' if shut else "")
    )

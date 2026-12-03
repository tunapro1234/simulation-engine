"""search.html (CONTRACT "Search loop", 3 Dec): the search's trial log as one page. One table row per generation:
variants tried, best gain in per-category AUC and in DSC on SEARCH and on VALID, best AUC gain on the cells bought once, best
Brier change, spend. Then the 5 best variants with their code collapsed.
In: search/trials.jsonl, one trial per line (search/score.py's dict under "score" with "set" search or valid, or under
"search" and "valid"); lines of the same generation and variant are merged. Out: body() for build.py, which writes it
in every build; `python site/search_page.py` refreshes only search.html in the live site (run after appending trials).
"""
import fcntl
import json
import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "site"))
from parts import escape, shell, views  # noqa: E402

TRIALS = ROOT / "search" / "trials.jsonl"
AUC, DSC, BRIER = "AUC mean per category", "DSC (discrimination)", "brier"
COLUMNS = [  # (header, set, block, measure, lower is better)
    ("AUC gain, SEARCH", "search", None, AUC, False),
    ("DSC gain, SEARCH", "search", None, DSC, False),
    ("AUC gain, VALID", "valid", None, AUC, False),
    ("DSC gain, VALID", "valid", None, DSC, False),
    ("AUC gain on cells bought once, SEARCH", "search", "once", AUC, False),
    ("AUC gain on first purchases, SEARCH", "search", "first", AUC, False),
    ("AUC gain on stops, SEARCH", "search", "stop", AUC, False),
    ("Brier change, SEARCH", "search", None, BRIER, True),
]


def read(path=TRIALS):
    """Every trial line; a line being written right now is skipped."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def usd(t):
    cost = t.get("cost")
    if isinstance(cost, dict):
        cost = cost.get("usd")
    return float(t.get("usd") or cost or 0)


def code_of(t):
    """The variant's code: the file named in "path" if it is there, else the code or prompt in the line itself."""
    path = ROOT / t["path"] if t.get("path") else None
    if path and path.is_file():
        return path.read_text()
    code = t.get("code") or t.get("prompt") or ""
    return code if isinstance(code, str) else json.dumps(code, indent=1)


def variants(trials):
    """One entry per (generation, variant): its SEARCH and VALID scores, summed spend, code, who proposed it."""
    merged = {}
    for t in trials:
        generation = t.get("gen", t.get("generation"))
        if generation is None:  # else from the path, search/variants/gen<g>/<id>.py
            found = re.search(r"/gen(\d+)/", str(t.get("path") or ""))
            generation = int(found.group(1)) if found else 0
        name = str(t.get("variant") or t.get("name") or t.get("id") or "?")
        v = merged.setdefault((str(generation), name), {"gen": generation, "name": name, "search": None,
                                                         "valid": None, "usd": 0.0, "code": "", "who": "", "idea": ""})
        for key in ("search", "valid"):
            if isinstance(t.get(key), dict):
                v[key] = t[key]
        if isinstance(t.get("score"), dict):
            v[(t.get("set") or "search").lower()] = t["score"]
        v["usd"] += usd(t)
        v["code"] = v["code"] or code_of(t)
        v["who"] = v["who"] or str(t.get("who") or t.get("proposed_by") or "")
        v["idea"] = v["idea"] or str(t.get("idea") or "")
    return list(merged.values())


def measure(v, set_name, block, name):
    """The paired difference {diff, low, high} of one measure, or None."""
    score = v.get(set_name) or {}
    if block:
        score = score.get(block) or {}
    numbers = score.get("main") or score.get("diff") or {}
    found = numbers.get(name)
    return found if isinstance(found, dict) and "diff" in found else None


def best(rows, set_name, block, name, lower):
    found = [x for x in (measure(v, set_name, block, name) for v in rows) if x]
    if not found:
        return None
    pick = min if lower else max
    return pick(found, key=lambda x: x["diff"])


def cell(x):
    if not x:
        return '<td class="n">-</td>'
    sure = x["low"] > 0 or x["high"] < 0
    number = f'{x["diff"]:+.4f}'
    if sure:
        number = f"<b>{number}</b>"
    return f'<td class="n">{number}<small> [{x["low"]:+.4f}, {x["high"]:+.4f}]</small></td>'


def generations_table(all_variants):
    generations = sorted({str(v["gen"]) for v in all_variants}, key=lambda g: (len(g), g))
    head = '<th>generation</th><th class="n">variants</th>'
    head += "".join(f'<th class="n">best {escape(header)}</th>' for header, *_ in COLUMNS)
    head += '<th class="n">USD</th>'
    rows = ""
    for g in generations:
        of_gen = [v for v in all_variants if str(v["gen"]) == g]
        rows += f'<tr><td>{escape(g)}</td><td class="n">{len(of_gen)}</td>'
        rows += "".join(cell(best(of_gen, *column[1:])) for column in COLUMNS)
        rows += f'<td class="n">{sum(v["usd"] for v in of_gen):.2f}</td></tr>'
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


def rank(v):
    """SEARCH AUC-per-category gain, ties broken by SEARCH DSC gain (omega-talp, 3 Dec)."""
    auc, dsc = measure(v, "search", None, AUC), measure(v, "search", None, DSC)
    return (auc["diff"] if auc else float("-inf"), dsc["diff"] if dsc else float("-inf"))


def set_sizes(all_variants):
    """'SEARCH n people, VALID m people' from the scores themselves (the largest n seen per set)."""
    parts = []
    for set_name in ("search", "valid"):
        n = max([(v[set_name] or {}).get("n_people", 0) for v in all_variants] or [0])
        if n:
            parts.append(f"{set_name.upper()} {n:,} open people")
    return ", ".join(parts)


def top_cards(all_variants):
    cards = ""
    for v in sorted(all_variants, key=rank, reverse=True)[:5]:
        facts = [f"gen {v['gen']}"]
        for label, set_name, block in [("SEARCH AUC", "search", None), ("VALID AUC", "valid", None),
                                       ("bought once AUC", "search", "once"), ("first purchase AUC", "search", "first"),
                                       ("stop AUC", "search", "stop")]:
            x = measure(v, set_name, block, AUC)
            if x:
                facts.append(f"{label} {x['diff']:+.4f}")
        if v["who"]:
            facts.append(v["who"])
        idea = f"<p>{escape(v['idea'])}</p>" if v["idea"] else ""
        code = escape(v["code"] or "(code not in the log)")
        cards += (f'<details class="trial"><summary><b>{escape(v["name"])}</b> '
                  f'<small>{escape(" · ".join(facts))}</small></summary>'
                  f'{idea}<pre class="prompt"><code>{code}</code></pre></details>')
    return cards


def body(trials):
    head = (f'<section class="head">{views("search.html")}<h1>Search</h1>'
            '<p class="sub">Cheap trials on open people at a fake cutoff, each scored '
            "against the counts persona with the same cross-fitted calibration. Only the winner is ever scored on test "
            "people.</p></section>")
    if not trials:
        return head + '<section class="panel"><p class="empty">No trials yet.</p></section>'
    all_variants = variants(trials)
    total = sum(v["usd"] for v in all_variants)
    sizes = set_sizes(all_variants)
    note = (f'<p class="note">{len(all_variants)} variants, {total:.2f} USD{"; " + sizes if sizes else ""}. '
            "Each number is this variant minus the counts persona, with a 95% interval from resampling people; "
            "bold = the interval excludes 0. Each column shows its own best variant. AUC and DSC up, Brier down are better.</p>")
    return (head + f'<section class="panel"><h2>By generation</h2>{generations_table(all_variants)}{note}</section>'
            '<section class="panel"><h2>Top 5 variants</h2><p class="note">Ranked by the AUC-per-category gain on SEARCH, '
            f"ties broken by the DSC gain. Open one to see its code.</p>{top_cards(all_variants)}</section>")


def page(trials=None):
    return shell("Search", "experiments.html", body(read() if trials is None else trials))


if __name__ == "__main__":  # refresh search.html in the live site only, never during a full publish (same lock)
    lock = open(ROOT / "site" / ".publish.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    live = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "site" / "cikti"
    new = live / "search.html.new"
    new.write_text(page())
    os.replace(new, live / "search.html")
    print("search.html:", len(read()), "trial lines")

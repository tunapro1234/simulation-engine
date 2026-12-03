"""Experiments page (experiments.html, Tuna 2 Dec): one row per experiment, its features and every number it measured as
columns. The number columns come from result.json generically: any top-level metric with a "value", the vs_parent and
vs_constant differences, the top-10% chart, the repeat spread, people and cost; a new metric shows up without code changes.
list.js filters (a select per key feature plus a text box over the words of the header search), sorts by any header and
shows or hides columns (key ones shown first). Without the script the whole table shows, newest first."""
from parts import VERDICT, escape, short_id, views

FILTERS = ["tree", "persona", "predictor", "model", "verdict", "sample"]  # the features with a select above the table
FEATURES = ["date", "name", "tree", "parent", "persona", "predictor", "model", "sample", "repeats", "calibrator", "weights",
            "verdict"]
HIDDEN_FEATURES = {"tree", "sample", "repeats", "calibrator", "weights"}  # shown when ticked under "columns" (tree, sample: filters)
FIRST = ["brier", "accuracy", "share_error"]  # number columns in this order, then other metrics, then the rest below


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def numbers(r):
    """Every directly readable number of a result, by column name."""
    out = {k: v["value"] for k, v in r.items() if isinstance(v, dict) and is_number(v.get("value"))}
    top = (r.get("charts") or {}).get("top_tenth") or {}
    if "model" in top:
        out["top-10%"], out["base rate"] = top["model"], top["base"]
    for side in ("vs_parent", "vs_constant"):
        for k, v in (r.get(side) or {}).items():
            if isinstance(v, dict) and is_number(v.get("value")):
                out[f"{side.replace('_', ' ')} {k}"] = v["value"]
    for k, v in (r.get("repeat_spread") or {}).items():
        if is_number(v):
            out[f"repeat sd {k}"] = v
    cost = r.get("cost") or {}
    out["people"] = (r.get("vs_constant") or {}).get("n_people")
    # new spend only (cost.usd_new): cost.usd counts cached answers again. Blank when the run did not record it.
    out["new spend USD"] = cost.get("usd_new") if cost.get("calls") else (cost.get("usd") or 0.0)
    out["seconds"] = cost.get("seconds")
    return {k: v for k, v in out.items() if is_number(v)}


def order(key):
    groups = ["vs parent", "vs constant", "repeat sd"]
    if key in FIRST:
        return (0, FIRST.index(key), key)
    if key in ("top-10%", "base rate"):
        return (2, key != "top-10%", key)
    for i, g in enumerate(groups):
        if key.startswith(g):
            return (3 + i, key != f"{g} brier", key)
    if key in ("people", "new spend USD", "seconds"):
        return (9, ["people", "new spend USD", "seconds"].index(key), key)
    return (1, 0, key)  # any other top-level metric (weekly_error, pd_mix_error, ...)


def cell(v, key):
    if v is None:
        return '<td class="n" data-v=""></td>'
    if key.startswith("vs "):
        text = f"{v:+.4f}"
    elif key in ("people", "seconds") or key == "new spend USD":
        text = f"{v:,.0f}" if key != "new spend USD" else f"{v:.2f}"
    else:
        text = f"{v:.4f}" if abs(v) < 1 else f"{v:.3g}"
    return f'<td class="n" data-v="{v}">{text}</td>'


def page(experiments, tree_of, words):
    by_name = {d["name"]: d for d in experiments}
    measured = [numbers(d["result"] or {}) for d in experiments]
    keys = sorted({k for m in measured for k in m}, key=order)
    shown = {"brier", "vs parent brier", "top-10%", "new spend USD"}  # the key columns; the rest under "columns"
    rows, choices = [], {k: set() for k in FILTERS}
    for d, m in zip(experiments, measured):
        s, r, parent = d["setup"], d["result"], d["plan"]["parent"]
        verdict = "not run yet" if not r else d["verdict"] or ("root" if not parent else "no verdict")
        feature = {"tree": tree_of(d, by_name) or "root", "persona": s.get("persona"), "predictor": s.get("predictor"),
                   "model": s.get("model") or "default", "verdict": verdict, "sample": s.get("sample", "test-all")}
        for k in FILTERS:
            choices[k].add(feature[k])
        calibrator = s.get("calibrator") or ("default" if "calibrated" in (s.get("predictor") or "") else "")
        cells = [
            f'<td data-v="{d["name"][:15]}">{d["name"][5:10]} {d["name"][11:13]}:{d["name"][13:15]}</td>',
            f'<td class="name"><a href="{d["name"]}.html">{escape(d["name"][16:])}</a></td>',
            *(f"<td>{escape(str(v))}</td>" for v in [feature["tree"], short_id(parent) if parent else "", feature["persona"],
                                                     feature["predictor"], feature["model"], feature["sample"]]),
            f'<td class="n" data-v="{s.get("repeats", 1)}">{s.get("repeats", 1)}</td>',
            f"<td>{escape(calibrator)}</td>",
            f'<td>{escape(s.get("weights") or "")}</td>',
            f'<td data-v="{verdict}"><span class="dot {VERDICT.get(verdict, "")}"></span> {verdict}</td>',
            *(cell(m.get(k), k) for k in keys),
        ]
        data = " ".join(f'data-{k}="{escape(str(v))}"' for k, v in feature.items())
        rows.append(f'<tr {data} data-text="{escape(words(d).lower())}">{"".join(cells)}</tr>')
    heads = "".join(f'<th data-default="{int(h not in HIDDEN_FEATURES)}">{h}</th>' for h in FEATURES)
    heads += "".join(f'<th class="n" data-default="{int(k in shown)}">{escape(k.replace("_", " "))}</th>' for k in keys)
    selects = "".join(f'<label>{k}<select data-key="{k}"><option value="">all</option>'
                      + "".join(f"<option>{escape(v)}</option>" for v in sorted(choices[k])) + "</select></label>"
                      for k in FILTERS)
    return (
        f'<section class="head">{views("experiments.html")}<h1>Experiments</h1>'
        f'<p class="sub">{len(experiments)} experiments, newest first. '
        "Click a column to sort it.</p></section>"
        f'<section class="panel"><div class="filters">{selects}'
        '<label>text<input type="search" data-key="text" placeholder="any word"></label>'
        '<small class="count"></small></div>'
        '<details class="columns"><summary>columns</summary><div class="ticks"></div></details>'
        f'<div class="table-wrap list"><table><thead><tr>{heads}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div></section><script src="list.js"></script>'
    )

"""Home's progress row (Tuna via omega-talp, 3 Dec 14:15; replaces the spend row): how many experiments of the tree
have run and their verdicts, and where the tree stands in one number: its best experiment against the tree's bar
(today Opus 0722 against LightGBM 1110 on the main target). The number comes from the saved paired-gap files on the
HDD (DETAILS/<experiment>/gap*.json, written by the scorers), never from a sum by hand: the experiment whose gap
against the bar has the lowest Brier difference wins.
In: the tree's members (build.tree_members, other-tree parents included and skipped here) and the bar's name.
Out: row() -> HTML.
"""
import json

from parts import escape, kpi, short_id
from run import DETAILS


def best_gap(members, bar):
    """(experiment, gap) with the lowest Brier difference against the bar, or None."""
    best = None
    for d in members:
        if d.get("other_tree") or d["name"] == bar:
            continue
        for path in sorted((DETAILS / d["name"]).glob("gap*.json")):
            try:
                gap = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if gap.get("against") != bar or "diff" not in (gap.get("brier") or {}):
                continue
            if best is None or gap["brier"]["diff"] < best[1]["brier"]["diff"]:
                best = (d, gap)
    return best


def signed(x):
    return f"{x:+.4f}".replace("-", "−")


def short(name):
    """'3 Dec 0722 llm-counts-calibrated-opus' from '2026-12-03-0722-llm-counts-calibrated-opus' (HHMM alone is ambiguous)."""
    return f"{short_id(name)} {name[16:]}"


def row(members, bar, bar_label="LightGBM"):
    own = [d for d in members if not d.get("other_tree")]
    done = [d for d in own if d["result"]]
    verdicts = [d["verdict"] for d in done if d["plan"]["parent"]]
    numbers = kpi("Experiments run", f"{len(done):,}", f"{len(own) - len(done)} planned")
    for colour, word in [("good", "held"), ("bad", "failed"), ("warn", "inconclusive")]:
        numbers += kpi(f'<span class="dot {colour}"></span> {word}', f"{verdicts.count(word):,}")
    rest = len(done) - sum(verdicts.count(w) for w in ("held", "failed", "inconclusive"))  # roots and runs without one
    numbers += kpi('<span class="dot"></span> baseline / no verdict', f"{rest:,}")  # the parts add up to the run count
    found = best_gap(own, bar) if bar else None
    if found:
        d, gap = found
        brier = gap["brier"]
        sub = (f'<a href="{d["name"]}.html">{escape(short(d["name"]))}</a> vs {escape(short(bar))}, '
               f'95% [{signed(brier["low"])}, {signed(brier["high"])}]')
        numbers += kpi(f"Best vs {escape(bar_label)}, Brier", signed(brier["diff"]), sub, "where")
    return f'<section class="kpis progress">{numbers}</section>'

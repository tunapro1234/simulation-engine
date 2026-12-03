"""search.html (CONTRACT "Search loop", 3 Dec): the search's trial log as one page. A table per generation (variants tried,
best per-category AUC gain on SEARCH and on VALID, best Brier change, spend), then the top 5 variants with their code
collapsed. Read from search/trials.jsonl, one trial per line (search/score.py's dict under "score", or under "search" and
"valid"). build.py writes it in every build; `python site/search_page.py` refreshes only search.html in the live site
(written next to it, then renamed over it), so a new trial shows without a full rebuild."""
import json, os, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "site"))
from parts import escape, shell  # noqa: E402

TRIALS = ROOT / "search" / "trials.jsonl"
AUC, BRIER = "AUC mean per category", "brier"


def read(path=TRIALS):
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a line being written right now
    return out


def scores(t):
    """{"search": score dict or None, "valid": ...} from either layout."""
    s = {k: t.get(k) for k in ("search", "valid") if isinstance(t.get(k), dict)}
    if not s and isinstance(t.get("score"), dict):
        s[(t.get("set") or "search").lower()] = t["score"]
    return {k: s.get(k) for k in ("search", "valid")}


def measure(score, name):
    if not score:
        return None
    m = score.get("main") or score.get("diff") or score
    return m.get(name) if isinstance(m.get(name), dict) else None


def usd(t):
    c = t.get("cost")
    return float(t.get("usd") or (c.get("usd") if isinstance(c, dict) else c) or 0)


def gen(t):
    return t.get("gen", t.get("generation", 0))


def name(t):
    return str(t.get("variant") or t.get("name") or t.get("id") or "?")


def fmt(x):
    if not x:
        return '<td class="n" data-v="">-</td>'
    sure = x["low"] > 0 or x["high"] < 0
    return (f'<td class="n" data-v="{x["diff"]}">{"<b>" if sure else ""}{x["diff"]:+.4f}{"</b>" if sure else ""}'
            f'<small> [{x["low"]:+.4f}, {x["high"]:+.4f}]</small></td>')


def best(rows, key, set_, lower=False, block=None):
    """block "once": search/score.py's bought-once cells inside that set's score."""
    pick = lambda s: (s or {}).get(block) if block else s
    xs = [measure(pick(scores(t)[set_]), key) for t in rows]
    xs = [x for x in xs if x]
    return (min if lower else max)(xs, key=lambda x: x["diff"]) if xs else None


def body(trials):
    head = ('<section class="head"><h1>Search</h1><p class="sub">Cheap trials on open people at a fake cutoff, each scored '
            "against the counts persona with the same cross-fitted calibration. Only the winner is ever scored on test people."
            "</p></section>")
    if not trials:
        return head + '<section class="panel"><p class="empty">No trials yet.</p></section>'
    gens = sorted({gen(t) for t in trials}, key=lambda g: (str(type(g)), g))
    rows = ""
    for g in gens:
        r = [t for t in trials if gen(t) == g]
        rows += (f"<tr><td>{escape(str(g))}</td><td class='n'>{len(r)}</td>{fmt(best(r, AUC, 'search'))}"
                 f"{fmt(best(r, AUC, 'valid'))}{fmt(best(r, AUC, 'search', block='once'))}"
                 f"{fmt(best(r, BRIER, 'search', lower=True))}"
                 f"<td class='n'>{sum(usd(t) for t in r):.2f}</td></tr>")
    total = sum(usd(t) for t in trials)
    table = ('<div class="table-wrap"><table><thead><tr><th>generation</th><th class="n">variants</th>'
             '<th class="n">best AUC per category gain, SEARCH</th><th class="n">best AUC gain, VALID</th>'
             '<th class="n">best AUC gain on cells bought once, SEARCH</th>'
             '<th class="n">best Brier change, SEARCH</th><th class="n">USD</th></tr></thead>'
             f"<tbody>{rows}</tbody></table></div>"
             f'<p class="note">{len(trials)} trials, {total:.2f} USD. Changes are this variant minus the counts persona, '
             "95% interval from resampling people; bold = the interval excludes 0. AUC up and Brier down are better.</p>")

    def rank(t):
        s = scores(t)
        x = measure(s["valid"], AUC) or measure(s["search"], AUC)
        return x["diff"] if x else float("-inf")
    top = sorted(trials, key=rank, reverse=True)[:5]
    cards = ""
    for t in top:
        s = scores(t)
        code = t.get("code") or t.get("prompt") or t.get("persona") or ""
        if not isinstance(code, str):
            code = json.dumps(code, indent=1)
        line = " · ".join(f"{k.upper()} AUC {measure(s[k], AUC)['diff']:+.4f}" for k in ("search", "valid") if measure(s[k], AUC))
        o = measure((s["search"] or {}).get("once"), AUC)
        line += f" · bought once AUC {o['diff']:+.4f}" if o else ""
        who = t.get("who") or t.get("proposed_by") or ""
        cards += (f'<details class="trial"><summary><b>{escape(name(t))}</b> <small>gen {escape(str(gen(t)))} · {line}'
                  f'{" · " + escape(str(who)) if who else ""}</small></summary>'
                  f'{"<p>" + escape(str(t["idea"])) + "</p>" if t.get("idea") else ""}'
                  f"<pre class=\"prompt\"><code>{escape(code)}</code></pre></details>")
    return (head + f'<section class="panel"><h2>By generation</h2>{table}</section>'
            f'<section class="panel"><h2>Top 5 variants</h2><p class="note">Ranked by AUC gain on VALID where it exists, '
            f"else on SEARCH. Open one to see its code.</p>{cards}</section>")


def page(trials=None):
    return shell("Search", "index.html", body(read() if trials is None else trials))


if __name__ == "__main__":  # refresh search.html in the live site only, never during a full publish (same lock as publish.sh)
    import fcntl
    lock = open(ROOT / "site" / ".publish.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    live = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "site" / "cikti"
    tmp = live / "search.html.new"
    tmp.write_text(page())
    os.replace(tmp, live / "search.html")
    print("search.html:", len(read()), "trials")

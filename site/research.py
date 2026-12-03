"""The Research tab (research.html) and the candidate datasets on the Data tab (Tuna via omega-main, 3 Dec).
research.html: one row per paper from site/papers.json (title, year, org, one-line finding, link, topic; "unverified"
when the reading notes could not confirm it; "withdrawn" for a paper arXiv removed, linked
to its ar5iv copy with no numbers), newest first, filtered by topic and text (research.js). Links go to arXiv
or the paper's official page only; no PDF is hosted here. A new paper is one new entry in papers.json.
candidates(): site/candidates.json, datasets beside the ones in use (status downloaded / candidate / not obtained): what a row is, its ground truth,
size, licence, link.
"""
import json
import pathlib

from parts import escape

HERE = pathlib.Path(__file__).parent
TOPICS = ["vectors-into-LLMs", "semantic IDs", "industry behaviour models", "text-only", "language for embeddings",
          "steering", "inside the LLM", "memory", "tabular and calibration", "marketing and choice models", "silicon samples",
          "virality-retention", "retention", "sharing", "contamination", "clean evaluation", "surveys"]  # the filter's order; others sort after
DOT = {"downloaded": "good", "not obtained": "warn"}  # candidate status -> dot colour; "candidate" stays grey
TAGS = {"unverified": "unverified", "withdrawn": "withdrawn from arXiv"}  # optional true fields -> a pill after the meta


def papers():
    return json.loads((HERE / "papers.json").read_text())


def page():
    rows = sorted(papers(), key=lambda p: (-p["year"], p["title"].lower()))
    topics = TOPICS + sorted({p["topic"] for p in rows} - set(TOPICS))
    items = ""
    for p in rows:
        meta = " · ".join(escape(str(x)) for x in [p["year"], p.get("org"), p["topic"]] if x)
        flag = "".join(f' <span class="tag">{t}</span>' for k, t in TAGS.items() if p.get(k))
        words = " ".join(str(p.get(k) or "") for k in ["title", "org", "finding", "topic", "year"]).lower()
        items += (f'<li data-topic="{escape(p["topic"])}" data-text="{escape(words)}">'
                  f'<a class="t" href="{escape(p["url"])}" rel="noopener">{escape(p["title"])}</a>'
                  f'<small>{meta}{flag}</small><p>{escape(p["finding"])}</p></li>')
    options = "".join(f"<option>{escape(t)}</option>" for t in topics)
    return (
        '<section class="head"><h1>Research</h1>'
        f'<p class="sub">{len(rows)} papers we read, one line each on what they found. Links go to arXiv or the '
        "official page.</p></section>"
        '<section class="panel"><div class="filters">'
        f'<label>topic<select data-key="topic"><option value="">all</option>{options}</select></label>'
        '<label>text<input type="search" data-key="text" placeholder="any word"></label>'
        '<small class="count"></small></div>'
        f'<ul class="papers">{items}</ul>'
        '<p class="note">"unverified": a number or claim we could only see in a figure, an abstract or the press, or not yet checked a second time. '
        '"withdrawn from arXiv": linked to the ar5iv HTML copy, no numbers given.</p>'
        '</section><script src="research.js"></script>'
    )


def candidates():
    """The Data tab's second section: datasets we may use next. Status: downloaded (on disk, no runs yet), candidate, not obtained."""
    rows = ""
    for c in json.loads((HERE / "candidates.json").read_text()):
        check = f'<p class="note">Not verified: {escape(c["unverified"])}.</p>' if c.get("unverified") else ""
        rows += (
            f'<li><div class="name"><b>{escape(c["name"])}</b><small>{escape(c["size"])}</small>'
            f'<small class="disk"><span class="dot {DOT.get(c["status"], "")}"></span> {escape(c["status"])}</small></div>'
            f'<div class="what"><p>A row is {escape(c["row"])}. Ground truth: {escape(c["ground_truth"])}. '
            f'Content: {escape(c["content"])}.</p>'
            f'<p class="note">Licence: {escape(c["licence"])} · <a href="{escape(c["url"])}" rel="noopener">link</a></p>'
            f"{check}</div></li>"
        )
    return ('<section class="panel"><h2>Candidates</h2><p class="note">Datasets for share, A/B and watch-time questions, from their '
            f'public pages. Downloaded: on disk, no runs on them yet. Not obtained: not available to us so far.</p>'
            f'<ul class="items">{rows}</ul></section>')

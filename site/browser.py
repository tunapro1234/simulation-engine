"""Code tab: a small static file browser (Tuna, 2 Dec: not vim, no password) showing only the experiment's part: its own
folder and the files it used at its commit (not the whole repo).
Each file is written once as a highlighted HTML piece, site/cikti/code/<commit>/<path>.html, shared by experiments on
the same commit; code.js fetches the clicked one. A piece already on the live site is linked, not written again.
Skipped: dot-files, binaries, parquet, files over 200 KB."""
import json
import os
import re
import shutil
import subprocess

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_for_filename
from pygments.util import ClassNotFound

from parts import escape

MAX_BYTES = 200_000
SKIP_ENDINGS = (".parquet", ".woff2", ".png", ".jpg", ".pdf", ".zip", ".gz")
FORMATTER = HtmlFormatter(linenos="table", cssclass="hl")
IMPORT = re.compile(r"^from ((?:model|data|verification)\.[\w.]+) import ([\w, ]+)", re.M)  # repo imports in a file
written = set()  # (commit, path) already in this build


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def carry(old, new):
    """Puts the live site's copy of an unchanged file into the new build (a hard link: no rewrite). False if none."""
    if not old.exists():
        return False
    new.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(old, new)
    except OSError:
        shutil.copy2(old, new)
    return True


TITLE = re.compile(rb'("title":\s*)"(?:[^"\\]|\\.)*"')  # a JSON "title" value


def files(root, commit, paths):
    """The given files or folders at a commit, as file paths, without the ones the browser does not show."""
    shown = []
    for line in git(root, "ls-tree", "-r", "-l", commit, "--", *paths).decode().splitlines():
        meta, path = line.split("\t", 1)
        size = meta.split()[3]  # "-" for a submodule
        hidden = any(part.startswith(".") for part in path.split("/"))
        too_big = not size.isdigit() or int(size) > MAX_BYTES
        if not (hidden or too_big or path.endswith(SKIP_ENDINGS)):
            shown.append(path)
    return shown


def rows_off(root, commit, path, raw):
    """result.json of a dataset whose rows may not be republished (rees46, publish_rows False): example_person (one
    person's predictions and outcomes) replaced by a note (CONTRACT, public repo 3 Dec). Other datasets unchanged."""
    from download import dataset  # lazy: loads the dataset once per data and cutoff
    plan = json.loads(git(root, "show", f"{commit}:{path.rsplit('/', 1)[0]}/plan.json"))
    if dataset(plan["setup"]).get("publish_rows", True):
        return raw
    result = json.loads(raw)
    result.pop("example_person", None)
    result["example_person"] = "not published: per-person rows of this dataset stay off the site (CONTRACT)"
    return json.dumps(result, ensure_ascii=False, indent=1).encode()


def write(root, out, live, commit, paths):
    """Writes (or carries over from the live site) the highlighted pieces; returns the paths that are text."""
    shown = []
    for path in paths:
        piece = f"code/{commit}/{path}.html"
        private = path.endswith("result.json")  # example_person item titles: never on a site page (omega-main, 2 Dec)
        if (commit, path) not in written and (private or not carry(live / piece, out / piece)):
            raw = git(root, "show", f"{commit}:{path}")
            if private:
                raw = TITLE.sub(rb'\1"[item title]"', raw)
                raw = rows_off(root, commit, path, raw)
            if b"\0" in raw:
                continue
            try:
                lexer = get_lexer_for_filename(path)
            except ClassNotFound:
                lexer = TextLexer()
            (out / piece).parent.mkdir(parents=True, exist_ok=True)
            (out / piece).write_text(highlight(raw.decode("utf-8", "replace"), lexer, FORMATTER))
        written.add((commit, path))
        shown.append(path)
    return shown


def folder_html(paths, used, prefix=""):
    """Nested folders (<details>, open on click) and file links (#path); used files get an accent dot, and folders
    holding a used file start open so the dots show."""
    folders, here = {}, []
    for path in paths:
        rest = path[len(prefix):]
        if "/" in rest:
            folders.setdefault(rest.split("/")[0], []).append(path)
        else:
            here.append(path)
    html = ""
    for name in sorted(folders):
        inside = folder_html(folders[name], used, f"{prefix}{name}/")
        is_open = " open" if any(path in used for path in folders[name]) else ""
        html += f"<details{is_open}><summary>{escape(name)}/</summary><div>{inside}</div></details>"
    for path in here:
        dot = '<span class="dot accent"></span>' if path in used else ""
        html += f'<a href="#{escape(path)}">{escape(path[len(prefix):])}{dot}</a>'
    return html


def used_files(root, commit, setup):
    """The files an experiment ran at its commit: run.py, its loader, persona, predictor, the world model, the constant
    baseline, the weights if any, and every repo file these import (followed through 'from model/data/verification...')."""
    start = [
        "run.py",
        f"data/{setup['data']}/load.py",
        f"model/persona/{setup.get('persona')}/persona.py",  # a missing key names no file: not present, skipped
        f"model/predictor/{setup.get('predictor')}/predict.py",
        "model/world/world.py",
        "model/predictor/constant/predict.py",
    ]
    if setup.get("weights"):
        start.append("data/weights/weights.py")
    present = set(files(root, commit, start))
    used, todo = [], [p for p in start if p in present]
    while todo:
        path = todo.pop(0)
        if path in used:
            continue
        used.append(path)
        source = git(root, "show", f"{commit}:{path}").decode("utf-8", "replace")
        for module, names in IMPORT.findall(source):  # a module, or modules of a package ("from model.predictor import calibration")
            base = module.replace(".", "/")
            todo += files(root, commit, [base + ".py"] + [f"{base}/{n.split()[0]}.py" for n in names.split(",") if n.strip()])
    return used


def page(root, out, live, d, commit, head):
    """The Code tab body: the experiment's own folder (from the newest commit: its result is committed after the run)
    and the files it used (from its commit). The predictor opens first when the address has no #path."""
    own = f"experiments/{d['name']}/"
    own_files = write(root, out, live, head, files(root, head, [own]))
    used = write(root, out, live, commit, used_files(root, commit, d["setup"]))
    first = next((p for p in used if p.startswith("model/predictor/")), used[0])
    own_list = folder_html(own_files, set(), own)
    own_folder = f'<details open><summary>{escape(d["name"])}/</summary><div>{own_list}</div></details>'
    tree = own_folder + folder_html(used, set(used))
    return (
        '<link rel="stylesheet" href="code.css">'
        f'<div class="browser"><details class="files" id="tree"><summary>{len(used)} files used, at commit {commit}'
        f'</summary><nav>{tree}</nav></details>'
        f'<div id="file" data-first="{escape(first)}" data-own="{escape(own)}" data-commit="{commit}" '
        f'data-own-commit="{head}"></div></div>'
        '<script src="code.js"></script>'
    )


def style():
    """Colours for the highlighted code (written once as code.css)."""
    return FORMATTER.get_style_defs(".hl")

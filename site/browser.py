"""Code tab: a small static file browser (Tuna, 2 Dec: not vim, no password).
At publish time every text file of the repo at an experiment's commit is written as one highlighted HTML piece,
site/cikti/code/<commit>/<path>.html, shared by experiments on the same commit; code.js fetches the clicked one.
Skipped: dot-files, site/cikti, binaries, parquet, files over 200 KB."""
import subprocess

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_for_filename
from pygments.util import ClassNotFound

from parts import escape

MAX_BYTES = 200_000
SKIP_ENDINGS = (".parquet", ".woff2", ".png", ".jpg", ".pdf", ".zip", ".gz")
FORMATTER = HtmlFormatter(linenos="table", cssclass="hl")
written = set()  # (commit, path) already on disk in this build


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout


def files(root, commit, folder=""):
    """Paths of the text files at a commit that the browser shows, optionally only under one folder."""
    paths = []
    for line in git(root, "ls-tree", "-r", "-l", commit, "--", folder or ".").decode().splitlines():
        meta, path = line.split("\t", 1)
        size = meta.split()[3]  # "-" for a submodule
        hidden = any(part.startswith(".") for part in path.split("/"))
        too_big = not size.isdigit() or int(size) > MAX_BYTES
        if hidden or too_big or path.startswith("site/cikti/") or path.endswith(SKIP_ENDINGS):
            continue
        paths.append(path)
    return paths


def write(root, out, commit, paths):
    """Writes the highlighted pieces; returns the paths that are text (binaries are dropped)."""
    shown = []
    for path in paths:
        target = out / "code" / commit / f"{path}.html"
        if (commit, path) not in written:
            raw = git(root, "show", f"{commit}:{path}")
            if b"\0" in raw:
                continue
            try:
                lexer = get_lexer_for_filename(path)
            except ClassNotFound:
                lexer = TextLexer()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(highlight(raw.decode("utf-8", "replace"), lexer, FORMATTER))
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


def used_files(setup):
    """The files an experiment ran: its loader, persona, predictor, the world model, scoring and run.py."""
    return [
        f"data/{setup['data']}/load.py",
        f"model/persona/{setup['persona']}/persona.py",
        f"model/predictor/{setup['predictor']}/predict.py",
        "model/world/world.py",
        "verification/score.py",
        "verification/compare.py",
        "run.py",
    ]


def page(root, out, d, commit, head, used, first):
    """The Code tab body. The experiment's own folder comes from the newest commit (its result is committed after the
    run); everything else from the experiment's commit. first: the file shown when the address has no #path."""
    own = f"experiments/{d['name']}/"
    own_files = write(root, out, head, files(root, head, own))
    repo_files = write(root, out, commit, [p for p in files(root, commit) if not p.startswith("experiments/")])
    own_list = folder_html(own_files, used, own)
    own_folder = f'<details open><summary>{escape(d["name"])}/</summary><div>{own_list}</div></details>'
    tree = own_folder + folder_html(repo_files, used)
    return (
        '<link rel="stylesheet" href="code.css">'
        f'<div class="browser"><details class="files" id="tree"><summary>Files at commit {commit}</summary>'
        f'<nav>{tree}</nav></details>'
        f'<div id="file" data-first="{escape(first)}" data-own="{escape(own)}" data-commit="{commit}" '
        f'data-own-commit="{head}"></div></div>'
        '<script src="code.js"></script>'
    )


def style():
    """Colours for the highlighted code (written once as code.css)."""
    return FORMATTER.get_style_defs(".hl")

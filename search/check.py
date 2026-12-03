"""Static check of a variant file (CONTRACT "Search loop"; owner omega-verification since 3 Dec 06:40, from omega-model's
draft). Run before any variant code is executed:
    .venv/bin/python -m search.check search/variants/gen2/<id>.py     # exit 0 = ok, else the reasons on stdout
Allowed imports: pandas, numpy, math, datetime, collections, re and a few more pure standard modules; plus our own
search.seedlib, search.variants.*, model.persona.*, model.predictor.llm.predict (the gen-1 seeds use them). Not allowed: open/exec/eval/compile/__import__,
os/sys/subprocess, files, network, randomness, the clock, dunder attributes. FORMAT must be one of seedlib.ANSWER and
write() must exist. At most 200 lines. Then a smoke run of write() on 3 made-up people (no data read) in a subprocess
with a timeout. The runner (search/run_gen.py) executes variant code only in a subprocess, with no API key, and with a timeout."""
import ast, pathlib, subprocess, sys

MAX_LINES, MAX_CHARS = 200, 16000
MODULES = {"pandas", "numpy", "math", "datetime", "collections", "itertools", "functools", "statistics", "re", "json",
           "string", "textwrap", "typing", "dataclasses", "operator", "search.seedlib", "model.predictor.llm.predict"}
PREFIXES = ("model.persona.", "search.variants.")
BANNED = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr", "delattr",
          "input", "breakpoint", "memoryview", "client", "read_csv", "read_parquet", "read_json", "read_pickle", "to_csv",
          "to_parquet", "to_pickle", "read_text", "write_text", "now", "today", "random",
          # file, process and network ways in through numpy / pandas / pathlib (3 Dec)
          "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt", "genfromtxt", "fromfile", "tofile", "memmap",
          "fromregex", "DataSource", "HDFStore", "ExcelWriter", "ExcelFile", "io", "ctypeslib", "lib", "testing", "f2py",
          "distutils", "compat", "util", "os", "sys", "subprocess", "builtins", "importlib", "pathlib", "Path", "shutil",
          "socket", "urllib", "requests", "anthropic", "system", "popen", "spawn", "mro",
          "to_excel", "to_hdf", "to_sql", "to_json", "to_feather", "to_xml", "to_clipboard", "to_stata", "to_orc", "to_gbq",
          "to_html", "to_latex", "to_markdown", "write_bytes", "read_bytes", "unlink", "mkdir"}
PREFIX_BANNED = ("read_", "__")  # pd.read_* of any kind; any dunder name or attribute
FORMATS = {"probs-json", "rank", "days-until"}


def problems(code) -> list:
    out = []
    if len(code.splitlines()) > MAX_LINES or len(code) > MAX_CHARS:
        out.append(f"too long: {len(code.splitlines())} lines, {len(code)} chars (max {MAX_LINES}, {MAX_CHARS})")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return out + [f"syntax error: {e}"]
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] if node.level == 0 else ["(relative import)"]
        for m in names:
            if m not in MODULES and not m.startswith(PREFIXES):
                out.append(f"line {node.lineno}: import {m} not allowed")
        word = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
        if word and (word in BANNED or word.startswith(PREFIX_BANNED)) and word != "__name__":
            out.append(f"line {node.lineno}: {word} not allowed")
        if isinstance(node, ast.alias) and (node.name in BANNED or (node.asname or "") in BANNED):
            out.append(f"line {node.lineno}: import name {node.name} not allowed")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            out.append(f"line {node.lineno}: global/nonlocal not allowed")
    top = {t.id: n.value for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    if not (isinstance(top.get("FORMAT"), ast.Constant) and top["FORMAT"].value in FORMATS):
        out.append(f"FORMAT must be a literal, one of {sorted(FORMATS)}")
    if "write" not in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}:
        out.append("no write(history, categories, cutoff, context=None)")
    return out


SMOKE = """
import importlib.util, sys, pandas as pd
spec = importlib.util.spec_from_file_location("v", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cats = ["Cat A", "Cat B, Things", "Cat C"]
h = pd.DataFrame({"person": ["p1", "p1", "p1", "p2", "p2"],
                  "date": pd.to_datetime(["2021-01-05", "2021-06-01", "2021-06-01", "2021-03-03", "2020-08-30"]),
                  "category": ["Cat A", "Cat B, Things", "Cat A", "Cat C", "Cat C"],
                  "title": ["a thing", "b thing", "a thing", "c thing", "c thing, older"],
                  "price": [9.99, 20.0, float("nan"), 5.0, 4.5], "quantity": [1, 2, 1, 1, 3]})
cutoff = pd.Timestamp("2021-09-01")
ctx = m.prepare(h, cats, cutoff) if hasattr(m, "prepare") else None
for p in ["p1", "p2", "p3"]:  # p3 never bought anything
    text = m.write(h[h["person"] == p].reset_index(drop=True), cats, cutoff, ctx)
    assert isinstance(text, str) and all(c in text for c in cats), "the prompt must name every category"
print("ok")
"""


def smoke(path) -> list:
    env = {"PYTHONPATH": str(pathlib.Path(__file__).resolve().parent.parent), "OMEGA_ANTHROPIC_KEY_FILE": "/nonexistent/no-key",
           "PATH": "/usr/bin:/bin"}
    try:
        r = subprocess.run([sys.executable, "-c", SMOKE, str(path)], env=env, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return ["smoke run: timeout"]
    return [] if r.returncode == 0 else [f"smoke run failed: {(r.stderr or r.stdout).strip().splitlines()[-1:]}"]


def check(path) -> list:
    found = problems(pathlib.Path(path).read_text())
    return found or smoke(path)


if __name__ == "__main__":
    bad = check(sys.argv[1])
    print("\n".join(bad) if bad else "ok")
    sys.exit(1 if bad else 0)

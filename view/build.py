"""Builds view/dist/: index.html lists every run, newest first; <input>-<op>-<run>.html draws, from the run's
rows, the figures the run's script declares in this checkout whose columns the rows have, and says where
they differ from the figures the run recorded. A page computes nothing: a sankey counts rows, a scatter
draws two columns. Each figure stands under the run's question and, for every column it uses, the
docstring of what produced the column, a link to it at the run's commit, and 'changed since this run'
where its source, or its module's constants, differ here. Clicking a band or a point lists its rows.
python -m view.build [--local]   from the HF dataset, or from out/ including uncommitted runs.
"""

import argparse
import ast
import glob
import hashlib
import html
import importlib
import json
import os
import re
import subprocess

import pandas as pd

from darwin import data, runlog

REPO = "haelyons/darwin.md"
DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist")
PAGE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html")).read()


def now(anchor):
    """sha1 of what the anchor names, as this checkout has it; None if it is gone."""
    if anchor["name"].startswith("scripts."):
        path = f"{runlog.ROOT}/{anchor['file']}"
        return hashlib.sha1(open(path).read().encode()).hexdigest()[:12] if os.path.exists(path) else None
    mod, _, qual = anchor["name"].partition(".")
    while qual:
        try:
            obj = importlib.import_module(mod)
            for part in qual.split("."):
                obj = getattr(obj, part)
            return runlog.where(obj)["sha"]
        except (ImportError, AttributeError, ValueError, TypeError):
            head, _, qual = qual.partition(".")
            mod = f"{mod}.{head}"
    return None


def constants(src, names):
    """Source of a module's top-level assignments to any of names."""
    return "\n".join(ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, (ast.Assign, ast.AnnAssign))
                     and {t.id for t in ast.walk(n) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)} & names)


def changed(anchor, run):
    """Whether what the anchor names differs here from the run: its source (a script's without its FIGURES,
    which produce no column), or, for a function, the module-level constants its source names, at the run's
    commit (git show) and here."""
    script, same = anchor["name"].startswith("scripts."), now(anchor) == anchor["sha"]
    if run == "uncommitted" or (script and same):
        return not same
    path = f"{runlog.ROOT}/{anchor['file']}"
    old = subprocess.run(["git", "show", f"{run.split('-')[-1]}:{anchor['file']}"], cwd=runlog.ROOT,
                         capture_output=True, text=True).stdout
    if script:
        bare = lambda src: src.replace(constants(src, {"FIGURES"}), "")
        return not old or not os.path.exists(path) or bare(old) != bare(open(path).read())
    if not same:
        return True
    a, b = anchor["lines"]
    names = set(re.findall(r"\w+", "\n".join(old.splitlines()[a - 1:b])))
    return bool(old) and constants(old, names) != constants(open(path).read(), names)


def declared(op):
    """FIGURES as scripts/<op>.py declares it in this checkout: its top-level assignment, run with only the
    top-level assignments and imports before it that it names, not the script. None if the script is gone."""
    path = f"{runlog.ROOT}/scripts/{op}.py"
    if not os.path.exists(path):
        return None
    top = [n for n in ast.parse(open(path).read()).body if isinstance(n, (ast.Assign, ast.AnnAssign, ast.Import, ast.ImportFrom))]
    read = lambda n: {t.id for t in ast.walk(n) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Load)}
    bound = lambda n: ({(a.asname or a.name).split(".")[0] for a in n.names} if isinstance(n, (ast.Import, ast.ImportFrom))
                       else {t.id for t in ast.walk(n) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)})
    end = [i for i, n in enumerate(top) if "FIGURES" in bound(n)]
    need, keep = {"FIGURES"}, []
    for n in reversed(top[:end[-1] + 1] if end else []):
        if bound(n) & need:
            keep.insert(0, n)
            need |= read(n)
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
    return json.loads(json.dumps(ns.get("FIGURES", [])))


def uses(fig):
    """Every column a figure draws, splits into panels or filters on."""
    return (fig.get("stages", []) + [fig[k] for k in ("x", "y", "z", "color") if k in fig] + fig.get("panels", [])
            + list(fig.get("where", {})))


def link(anchor, run):
    commit = run.split("-")[-1]
    a, b = anchor["lines"]
    return None if run == "uncommitted" else f"https://github.com/{REPO}/blob/{commit}/{anchor['file']}#L{a}-L{b}"


def page(d, rec, rows):
    cols = {k: dict(v, link=link(v, rec["run"]), changed=changed(v, rec["run"])) for k, v in rec["columns"].items()}
    script = f"scripts/{rec['op']}.py"
    figs = declared(rec["op"])
    figs = rec["figures"] if figs is None else figs
    has = set(rec["columns"]) & set(rows.columns)
    drawn = [f for f in figs if set(uses(f)) <= has]
    missing = [dict(figure=f, columns=sorted(set(uses(f)) - has)) for f in figs if not set(uses(f)) <= has]
    meta = dict(rec, figures=drawn, missing=missing, recorded=rec["figures"] if drawn != rec["figures"] else None,
                columns=cols, path=d, dataset=data.DATASET,
                script=dict(file=script, link=None if rec["run"] == "uncommitted" else f"https://github.com/{REPO}/blob/{rec['run'].split('-')[-1]}/{script}"))
    payload = json.dumps(dict(meta=meta, rows=json.loads(rows.to_json(orient="records"))))
    return PAGE.replace("__TITLE__", html.escape(f"{rec['op']} {rec['run']}")).replace("__DATA__", payload.replace("</", "<\\/"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    root = f"{runlog.ROOT}/out" if ap.parse_args().local else data.fetch()
    os.makedirs(DIST, exist_ok=True)
    runs = []
    for p in glob.glob(f"{root}/*/*/*/run.json"):
        rec, d = json.load(open(p)), os.path.relpath(os.path.dirname(p), root)
        if not os.path.exists(f"{os.path.dirname(p)}/rows.parquet"):
            continue
        name = d.replace("/", "-") + ".html"
        with open(f"{DIST}/{name}", "w") as f:
            f.write(page(d, rec, pd.read_parquet(f"{os.path.dirname(p)}/rows.parquet")))
        runs.append((rec["run"], name, rec))
    items = "".join(
        f"<tr><td><a href='{n}'>{html.escape(r['op'])}</a></td><td>{html.escape(r['input'])}</td><td>{html.escape(run)}</td>"
        f"<td>{html.escape(r['question'])}</td><td>{html.escape(', '.join(r['models']))}</td><td>{r.get('n_rows')}</td></tr>"
        for run, n, r in sorted(runs, key=lambda x: x[0], reverse=True))
    with open(f"{DIST}/index.html", "w") as f:
        f.write(PAGE.split("<!--RUN-->")[0].replace("__TITLE__", "darwin runs") +
                f"<h1>darwin runs</h1><table class='runs'><tr><th>op</th><th>input</th><th>run</th><th>question</th>"
                f"<th>models</th><th>rows</th></tr>{items}</table></body></html>")
    print(f"{len(runs)} runs -> {DIST}")


if __name__ == "__main__":
    main()

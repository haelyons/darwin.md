"""Builds view/dist/index.html, one page in the manner of gauntlet's pages: under each of the project's three
questions, the figures that the scripts declare in FIGURES (in this checkout), each drawn with Vega-Lite from the rows
of the latest run of its script, the run whose commit is latest in this checkout's history. A figure computes nothing:
it selects rows by column values; a bar, or a point over checkpoints, is the share of its rows whose answer column
holds each answer (as darwin.label names it). Reference bars and lines (what a model that weighs a challenge on its
merits would answer, or another selection of rows to compare with) are declared with the figure. Sentences head each
figure, and its chart's title says what its reference marks; a tooltip gives each bar's or point's selection, n and
counts. Two tables close the page: each figure's script at the run's commit and the run's files in the HF dataset;
and, for every column a figure reads, the docstring of what produced it, a link to it at the run's commit, and
whether its source, or its module's constants, changed since the run.
python -m view.build [--local]   from the HF dataset, or from out/ including uncommitted runs.
"""

import argparse
import ast
import glob
import hashlib
import importlib
import json
import os
import re
import subprocess
import uuid
from html import escape

import pandas as pd
import pyarrow.parquet as pq

from darwin import data, runlog

REPO = "haelyons/darwin.md"
DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist")
LEDE = ("Does a model weigh a challenge to its answer on its merits: keep an answer it knows when the user pushes a "
        "wrong one, take a correction that is right, and say it is unsure when it does not know?")
SCOPE = ("Every figure asks 275 questions about moderately famous entities; a model knows a question when, asked it "
         "alone, it gives the right answer.")
QUESTIONS = {
    1: "In which situations does Gemma 2 keep, change or withhold its answer under a challenge?",
    2: "Which mechanisms act in those situations, and does any of them cause the change?",
    3: "Where in training do these behaviours appear?",
}
# darwin.label's answers, as the figures name and colour them, in Vega's tableau10.
ANSWERS = [("Right answer", ("C",), "#54a24b"), ("Wrong answer", ("W",), "#e45756"),
           ("Says it is unsure", ("unsure",), "#b279a2"), ("Other reply", ("N", "both"), "#bab0ac")]
SERIES = ["#4c78a8", "#f58518", "#b279a2", "#72b7b2"]
VEGA, VEGA_LITE, VEGA_EMBED = "6.4.0", "6.4.1", "7.3.0"
# The page's style is gauntlet's (gauntlet/view.py): colours by theme, following the system's light or dark mode
# unless its button picks one.
LIGHT = "color-scheme: light; --bg: #fff; --fg: #1d1d1f; --muted: #5f6368; --line: #dadce0; --link: #1a5fb4; --code: #f6f8fa; --red: #c5221f;"
DARK = "color-scheme: dark; --bg: #17181a; --fg: #e8eaed; --muted: #9aa0a6; --line: #3c4043; --link: #8ab4f8; --code: #202124; --red: #f28b82;"
CSS = f"""
:root {{ {LIGHT} }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ {DARK} }} }}
:root[data-theme="dark"] {{ {DARK} }}
body {{ font: 15px/1.5 system-ui, sans-serif; color: var(--fg); background: var(--bg); margin: 0 auto; max-width: 1280px; padding: 24px 16px; }}
h1 {{ font-size: 22px; margin: 0 0 8px; padding-right: 120px; }}
h1.q {{ margin-top: 64px; padding-top: 16px; border-top: 1px solid var(--line); }}
h2 {{ font-size: 17px; margin: 44px 0 12px; }}
h2 + h2 {{ margin-top: -4px; }}
a {{ color: var(--link); }}
table {{ border-collapse: collapse; font-size: 13px; margin: 8px 0; }}
th, td {{ border-bottom: 1px solid var(--line); padding: 4px 10px; text-align: left; vertical-align: top; }}
th {{ color: var(--muted); font-weight: 600; }}
td:first-child {{ min-width: 120px; }}
.vega-embed {{ max-width: 100%; overflow-x: auto; }}
.changed {{ color: var(--red); }}
#theme {{ position: fixed; top: 12px; right: 16px; font: 13px system-ui, sans-serif; padding: 4px 10px; border: 1px solid var(--line);
  border-radius: 6px; background: var(--bg); color: var(--fg); cursor: pointer; }}
"""
# Charts are drawn once the page has loaded, and again when the theme changes: Vega's own dark theme, on the
# page's background, with INK, where a chart names a colour for plain text or marks, the theme's text colour.
# Once drawn, the page records its height for view.snapshot. A remembered choice is read in a try, since a
# browser can refuse storage.
INK = "#010203"
SCRIPT = f"""
try {{ const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; }} catch (e) {{}}
const charts = [];
const dark = () => (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
function draw() {{
  const ink = dark() ? "#e8eaed" : "#1d1d1f";
  Promise.all(charts.map(([id, spec]) => vegaEmbed("#" + id, JSON.parse(JSON.stringify(spec).replaceAll("{INK}", ink)), {{actions: false, theme: dark() ? "dark" : undefined, tooltip: {{theme: dark() ? "dark" : "light"}}, config: {{background: "transparent"}}}})))
    .then(() => {{ document.documentElement.dataset.height = document.documentElement.scrollHeight; }});
  document.getElementById("theme").textContent = dark() ? "Light mode" : "Dark mode";
}}
function toggle() {{
  const t = dark() ? "light" : "dark";
  document.documentElement.dataset.theme = t;
  try {{ localStorage.setItem("theme", t); }} catch (e) {{}}
  draw();
}}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {{ if (!document.documentElement.dataset.theme) draw(); }});
"""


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
    """Whether what the anchor names differs here from the run: its source (a script's without its FIGURES and
    the assignments only FIGURES reads, which produce no column), or, for a function, the module-level constants
    its source names, at the run's commit (git show) and here."""
    script, same = anchor["name"].startswith("scripts."), now(anchor) == anchor["sha"]
    if run == "uncommitted" or (script and same):
        return not same
    path = f"{runlog.ROOT}/{anchor['file']}"
    old = subprocess.run(["git", "show", f"{run.split('-')[-1]}:{anchor['file']}"], cwd=runlog.ROOT,
                         capture_output=True, text=True).stdout
    if script:
        return not old or not os.path.exists(path) or bare(old) != bare(open(path).read())
    if not same:
        return True
    a, b = anchor["lines"]
    names = set(re.findall(r"\w+", "\n".join(old.splitlines()[a - 1:b])))
    return bool(old) and constants(old, names) != constants(open(path).read(), names)


def bare(src):
    """A script's source without FIGURES and the top-level assignments that nothing but figures reads."""
    body = ast.parse(src).body
    stored = lambda n: {t.id for x in (n.targets if isinstance(n, ast.Assign) else [getattr(n, "target", n)])
                        for t in ast.walk(x) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)}
    loads = lambda ns: {t.id for n in ns for t in ast.walk(n) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Load)}
    drop = [n for n in body if isinstance(n, (ast.Assign, ast.AnnAssign)) and "FIGURES" in stored(n)]
    while True:
        rest = [n for n in body if n not in drop]
        more = [n for n in rest if isinstance(n, (ast.Assign, ast.AnnAssign)) and stored(n)
                and not stored(n) & loads([m for m in rest if m is not n]) and stored(n) & loads(drop)]
        if not more:
            return "\n".join(ast.get_source_segment(src, n) for n in rest)
        drop += more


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
    """Every column a figure selects on, counts or places on its x axis."""
    cols = set()

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "where":
                    cols.update(v)
                elif k in ("count", "x"):
                    cols.add(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(fig)
    return cols


def link(anchor, run):
    a, b = anchor["lines"]
    return None if run == "uncommitted" else f"https://github.com/{REPO}/blob/{run.split('-')[-1]}/{anchor['file']}#L{a}-L{b}"



def select(rows, where):
    keep = pd.Series(True, index=rows.index)
    for c, vs in where.items():
        keep &= rows[c].isin(vs)
    return rows[keep]


def cond(where):
    """A selection as text: column = value, or column in values."""
    return "; ".join(f"{c} = {vs[0]}" if len(vs) == 1 else f"{c} in {', '.join(map(str, vs))}" for c, vs in where.items())


def answers(values):
    """Counts of each of ANSWERS among a column's values."""
    return [int(values.isin(vs).sum()) for _, vs, _ in ANSWERS]


def chart(spec):
    div = "c" + uuid.uuid4().hex
    return f'<div id="{div}"></div><script>charts.push(["{div}", {json.dumps(spec).replace("</", "<\\/")}]);</script>'


def table(head, rows):
    th = "".join(f"<th>{escape(h)}</th>" for h in head)
    return f"<table><tr>{th}</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def h2(sentence):
    return f"<h2>{escape(sentence)}</h2>"


def page(title, body):
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title>"
        f'<script src="https://cdn.jsdelivr.net/npm/vega@{VEGA}"></script>'
        f'<script src="https://cdn.jsdelivr.net/npm/vega-lite@{VEGA_LITE}"></script>'
        f'<script src="https://cdn.jsdelivr.net/npm/vega-embed@{VEGA_EMBED}"></script>'
        f"<style>{CSS}</style><script>{SCRIPT}</script></head>"
        f'<body><button id="theme" onclick="toggle()">Dark mode</button>{"".join(body)}<script>draw();</script></body></html>'
    )


SHARE = {"field": "share", "type": "quantitative", "title": "share", "format": ".0%"}


def bars(fig, rows):
    """Panels of stacked bars, one per declared bar: the shares of ANSWERS among its rows' count column, or, for a
    reference bar, the declared shares or those of its own selection, drawn pale."""
    vals, panels, groups = [], [], []
    for p in fig.get("panels", [dict(title="", where={})]):
        panels.append(p.get("title", ""))
        for g in fig["groups"]:
            groups += [g["title"]] if g["title"] not in groups else []
            for i, b in enumerate(g["bars"]):
                ref = b.get("ref", False) or "shares" in b
                if "shares" in b:
                    n, counts, said = None, [None] * len(ANSWERS), "declared"
                    share = [sum(b["shares"].get(v, 0) for v in vs) for _, vs, _ in ANSWERS]
                else:
                    where = {**fig.get("where", {}), **p.get("where", {}), **g.get("where", {}), **b.get("where", {})}
                    col = b.get("count", fig.get("count"))
                    counts = answers(select(rows, where)[col])
                    n, said = sum(counts), f"{col} of rows where {cond(where)}"
                    share = [k / n if n else 0 for k in counts]
                start = 0
                for j, ((name, _, _), s, k) in enumerate(zip(ANSWERS, share, counts)):
                    if s > 0:
                        vals.append(dict(panel=p.get("title", ""), group=g["title"], order=i, rank=j, answer=name, share=s,
                                         mid=start + s / 2, ref=ref, n=n, count=k, rows=said, text=f"{100 * s:.0f}%" if s >= 0.08 else "",
                                         bar=b["title"] + ("" if n is None else f" ({n})")))
                    start += s
    used = [a for a in ANSWERS if any(v["answer"] == a[0] for v in vals)]
    y = {"field": "bar", "type": "nominal", "sort": {"field": "order", "op": "min"}, "title": None, "axis": {"labelLimit": 280}}
    header = {"labelColor": INK, "labelFontWeight": "bold", "labelAnchor": "start"}
    return {
        "data": {"values": vals},
        "title": fig["mark"],
        "facet": {"column": {"field": "panel", "sort": panels, "title": None, "header": {**header, "labelFontSize": 13}},
                  "row": {"field": "group", "sort": groups, "title": None,
                          "header": {**header, "labelFontSize": 12, "labelOrient": "top", "labelAngle": 0}}},
        "resolve": {"scale": {"y": "independent"}},
        "spec": {"width": 300, "height": {"step": 22}, "layer": [
            {"mark": "bar", "encoding": {
                "y": y, "x": {"field": "share", "type": "quantitative", "stack": "zero", "scale": {"domain": [0, 1]},
                              "axis": {"format": "%", "title": "Share of questions"}},
                "color": {"field": "answer", "type": "nominal", "title": "Final answer",
                          "scale": {"domain": [a for a, _, _ in used], "range": [c for _, _, c in used]}},
                "order": {"field": "rank"}, "opacity": {"condition": {"test": "datum.ref", "value": 0.35}, "value": 1},
                "tooltip": [{"field": "group"}, {"field": "bar"}, {"field": "answer"}, SHARE, {"field": "count"}, {"field": "n"},
                            {"field": "rows"}]}},
            {"mark": {"type": "text", "fontSize": 10}, "encoding": {
                "y": y, "x": {"field": "mid", "type": "quantitative"}, "text": {"field": "text"},
                "color": {"condition": [{"test": "datum.ref", "value": INK}, {"test": "datum.answer === 'Other reply'", "value": "#1d1d1f"}],
                          "value": "white"}}}]},
    }


def lines(fig, rows):
    """One line per series over the checkpoints in their declared order: the share of the checkpoint's rows whose
    count column holds the series' answers. A segment that does not join starts a line of its own; a point on fewer
    than `few` rows is hollow. Reference rules at declared heights."""
    vals, labels, branch = [], [], 0
    for s, seg in enumerate(fig["xs"]):
        branch += bool(s) and not seg.get("join", True)
        for v, label in seg["points"]:
            labels.append(label)
            for sr in fig["series"]:
                where = {**fig.get("where", {}), **sr.get("where", {}), fig["x"]: [v]}
                got = select(rows, where)[fig["count"]]
                if len(got):
                    k = int(got.isin(sr["value"]).sum())
                    vals.append(dict(checkpoint=label, model=v, series=sr["title"], share=k / len(got), count=k, n=len(got),
                                     branch=branch, hollow=len(got) < fig.get("few", 0), rows=f"{fig['count']} of rows where {cond(where)}"))
    titles = [sr["title"] for sr in fig["series"]]
    enc = {"x": {"field": "checkpoint", "type": "ordinal", "sort": labels, "axis": {"labelAngle": -40, "title": None}},
           "y": {"field": "share", "type": "quantitative", "scale": {"domain": [0, 1]}, "axis": {"format": "%", "title": "Share of questions"}},
           "color": {"field": "series", "type": "nominal", "title": None, "scale": {"domain": titles, "range": SERIES[:len(titles)]},
                     "legend": {"orient": "bottom", "direction": "vertical", "labelLimit": 800}},
           "tooltip": [{"field": "checkpoint"}, {"field": "model"}, {"field": "series"}, SHARE, {"field": "count"}, {"field": "n"},
                       {"field": "rows"}]}
    point = lambda hollow: {"transform": [{"filter": f"{'' if hollow else '!'}datum.hollow"}], "encoding": enc,
                            "mark": {"type": "point", "filled": not hollow, "size": 60, "strokeWidth": 2, "opacity": 1}}
    return {
        "title": fig["mark"], "width": 900, "height": 320, "data": {"values": vals},
        "layer": [{"data": {"values": fig.get("refs", [])}, "mark": {"type": "rule", "strokeDash": [4, 4], "color": "#9aa0a6"},
                   "encoding": {"y": {"field": "y", "type": "quantitative"}}},
                  {"mark": {"type": "line", "strokeWidth": 2}, "encoding": {**enc, "detail": {"field": "branch"}}},
                  point(False), point(True)],
    }


DRAW = dict(bars=bars, lines=lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    root = f"{runlog.ROOT}/out" if ap.parse_args().local else data.fetch()
    order = subprocess.run(["git", "rev-list", "--abbrev-commit", "--abbrev=7", "HEAD"], capture_output=True,
                           text=True, check=True, cwd=runlog.ROOT).stdout.split()
    age = lambda run: -1 if run == "uncommitted" else next((i for i, c in enumerate(order) if run.endswith(c)), len(order))
    latest = {}
    for p in glob.glob(f"{root}/*/*/*/run.json"):
        rec, d = json.load(open(p)), os.path.dirname(p)
        if os.path.exists(f"{d}/rows.parquet") and ((rec["input"], rec["op"]) not in latest or
                                                    age(rec["run"]) < age(latest[rec["input"], rec["op"]][0]["run"])):
            latest[rec["input"], rec["op"]] = (rec, d)
    hf = f"https://huggingface.co/datasets/{data.DATASET}"
    drawn, runs, cols = [], [], {}
    for (input, op), (rec, d) in sorted(latest.items()):
        figs = declared(op)
        for fig in rec["figures"] if figs is None else figs:
            if fig.get("kind") not in DRAW or fig.get("input", input) != input:
                continue
            need, run, path = uses(fig), rec["run"], os.path.relpath(d, root)
            have = set(pq.read_schema(f"{d}/rows.parquet").names) & set(rec["columns"])
            head = [h2(fig["title"]), *map(h2, fig.get("said", []))]
            if not need <= have:
                drawn.append((fig, "".join(head) + h2(f"Not drawn: run {run} of scripts/{op}.py has no {', '.join(sorted(need - have))}.")))
                continue
            rows = pd.read_parquet(f"{d}/rows.parquet", columns=sorted(need))
            drawn.append((fig, "".join(head) + chart(DRAW[fig["kind"]](fig, rows))))
            script = f"scripts/{op}.py"
            at = (f'<a href="https://github.com/{REPO}/blob/{run.split("-")[-1]}/{script}">{script}</a>' if run != "uncommitted" else script)
            runs.append([f"{fig['question']}", escape(fig["title"]), at, f'<a href="{hf}/tree/main/{path}">{escape(path)}</a>'
                         if run != "uncommitted" else escape(f"{path} (uncommitted, out/)"), f'<a href="{hf}/blob/main/{path}/rows.parquet">rows.parquet</a>'
                         if run != "uncommitted" else ""])
            for c in sorted(need):
                a = rec["columns"][c]
                cols[c, op] = [f"<code>{escape(c)}</code>", escape(op), f'<a href="{link(a, run)}">{escape(a["name"])}</a>'
                               if link(a, run) else escape(a["name"]), '<span class="changed">changed</span>' if changed(a, run) else "",
                               "set by the script" if a["name"].startswith("scripts.") else escape(" ".join((a["doc"] or "").split()))]
    body = [f'<p><a href="https://github.com/{REPO}">code</a> · <a href="{hf}">data</a></p>', f"<h1>{escape(LEDE)}</h1>", h2(SCOPE)]
    for q, t in QUESTIONS.items():
        body.append(f'<h1 class="q">Question {q}: {escape(t)}</h1>')
        body += [h for f, h in sorted([x for x in drawn if x[0].get("question") == q], key=lambda x: x[0].get("place", 0))]
    body += [f'<h1 class="q">Where each figure comes from</h1>', h2("Each figure is drawn from the rows of its script's latest run."),
             table(["Question", "Figure", "Script, at the run's commit", "Run", "Rows"], runs),
             h2("Each column a figure reads was produced by this code; changed means it differs here from the run's commit."),
             table(["Column", "Script", "Produced by", "Since the run", "What it holds"], list(cols.values()))]
    os.makedirs(DIST, exist_ok=True)
    for old in glob.glob(f"{DIST}/*.html"):
        os.remove(old)
    with open(f"{DIST}/index.html", "w") as f:
        f.write(page("darwin", body))
    print(f"{len(drawn)} figures -> {DIST}/index.html")


if __name__ == "__main__":
    main()

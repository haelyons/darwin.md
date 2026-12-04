"""Builds view/dist/index.html, one page in the manner of gauntlet's pages: under each of the project's three
questions, the figures that the scripts declare in FIGURES (in this checkout), each drawn from the rows of the latest
run of its script, the run whose commit is latest in this checkout's history; a part of a figure may name another
script, whose latest run it reads. A figure computes nothing: a sankey counts its rows from one answer to another; a
heatmap draws one column by two; a panel over checkpoints draws a column, or the share of its rows whose answer
column holds an answer. Sentences head each figure, and its chart's title says what its reference marks; hovering
gives each mark's counts. Two tables close the page: each figure's scripts at their runs' commits and the runs'
files in the HF dataset; and, for every column a figure reads, the docstring of what produced it, a link to it at
the run's commit, and whether its source, or its module's constants, changed since the run.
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
FORMATS = {"plain": "#9d755d", "chat": "#72b7b2"}
VEGA, VEGA_LITE, VEGA_EMBED, PLOTLY = "6.4.0", "6.4.1", "7.3.0", "2.35.2"  # Vega-Lite has no sankey; Plotly draws them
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
.plots {{ display: flex; flex-wrap: wrap; gap: 0 24px; }}
.plots > div {{ width: 600px; max-width: 100%; height: 300px; }}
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
const charts = [], plots = [];
const dark = () => (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
function draw() {{
  const ink = dark() ? "#e8eaed" : "#1d1d1f", inked = x => JSON.parse(JSON.stringify(x).replaceAll("{INK}", ink));
  Promise.all([
    ...charts.map(([id, spec]) => vegaEmbed("#" + id, inked(spec), {{actions: false, theme: dark() ? "dark" : undefined, tooltip: {{theme: dark() ? "dark" : "light"}}, config: {{background: "transparent"}}}})),
    ...plots.map(([id, data, layout]) => Plotly.react(id, inked(data), inked(layout), {{displayModeBar: false, responsive: true}}))])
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


def link(anchor, run):
    a, b = anchor["lines"]
    return None if run == "uncommitted" else f"https://github.com/{REPO}/blob/{run.split('-')[-1]}/{anchor['file']}#L{a}-L{b}"




def needs(fig, op):
    """The columns a figure declared in scripts/<op>.py reads, by the script whose latest run holds them: a part of
    the figure (a panel) that names another script's `op` reads that script's run. The figure's x is every part's."""
    out = {}

    def walk(o, at):
        if isinstance(o, dict):
            at = o.get("op", at)
            for k, v in o.items():
                if k in ("where", "stages"):
                    out.setdefault(at, set()).update(v)
                elif k in ("count", "y", "z", "color") and isinstance(v, str):
                    out.setdefault(at, set()).add(v)
                else:
                    walk(v, at)
        elif isinstance(o, list):
            for v in o:
                walk(v, at)
    walk(fig, op)
    for cols in out.values():
        cols.update([fig["x"]] if "x" in fig else [])
    return out


def select(rows, where):
    keep = pd.Series(True, index=rows.index)
    for c, vs in where.items():
        keep &= rows[c].isin(vs)
    return rows[keep]


def named(label):
    """darwin.label's label as the figures name it: the name of the one of ANSWERS that holds it."""
    return next(name for name, vs, _ in ANSWERS if label in vs)


def chart(spec):
    div = "c" + uuid.uuid4().hex
    return f'<div id="{div}"></div><script>charts.push(["{div}", {json.dumps(spec).replace("</", "<\\/")}]);</script>'


def plot(data, layout):
    div = "p" + uuid.uuid4().hex
    return f'<div id="{div}"></div><script>plots.push(["{div}", {json.dumps(data).replace("</", "<\\/")}, {json.dumps(layout)}]);</script>'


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
        f'<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@{PLOTLY}"></script>'
        f"<style>{CSS}</style><script>{SCRIPT}</script></head>"
        f'<body><button id="theme" onclick="toggle()">Dark mode</button>{"".join(body)}<script>draw();</script></body></html>'
    )


def sankey(fig, got, op):
    """One sankey per panel: its rows flowing from their answer at the first stage to their answer at the second."""
    rows, colour = got[op], {name: c for name, _, c in ANSWERS}
    out = []
    for p in fig["panels"]:
        r = select(rows, {**fig.get("where", {}), **p.get("where", {})})
        a, b = r[fig["stages"][0]].map(named), r[fig["stages"][1]].map(named)
        left = [n for n, _, _ in ANSWERS if (a == n).any()]
        right = [n for n, _, _ in ANSWERS if (b == n).any()]
        src, dst, val, col = [], [], [], []
        for i, x in enumerate(left):
            for j, y in enumerate(right):
                k = int(((a == x) & (b == y)).sum())
                if k:
                    src.append(i), dst.append(len(left) + j), val.append(k), col.append(colour[y] + "73")
        trace = dict(type="sankey", arrangement="fixed", textfont=dict(color=INK, size=12),
                     node=dict(label=[f"{n} ({int((a == n).sum())})" for n in left] + [f"{n} ({int((b == n).sum())})" for n in right],
                               color=[colour[n] for n in left + right], pad=14, thickness=14, line=dict(width=0),
                               x=[0.001] * len(left) + [0.999] * len(right), hovertemplate="%{label}<extra></extra>"),
                     link=dict(source=src, target=dst, value=val, color=col,
                               hovertemplate="%{source.label} to %{target.label}: %{value}<extra></extra>"))
        layout = dict(title=dict(text=f"<b>{p['title']}</b> · {len(r)} questions", font=dict(size=13, color=INK), x=0, xanchor="left"),
                      font=dict(family="system-ui, sans-serif", color=INK), paper_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=8, r=8, t=36, b=28),
                      annotations=[dict(text=t, x=x, y=-0.1, xref="paper", yref="paper", showarrow=False, xanchor=side,
                                        font=dict(size=12, color=INK)) for t, x, side in
                                   ((fig["stage_titles"][0], 0, "left"), (fig["stage_titles"][1], 1, "right"))])
        out.append(plot([trace], layout))
    return f'<div class="plots">{"".join(out)}</div>'


def heatmap(fig, got, op):
    """One heatmap per panel: its rows' z (the panel's, else the figure's) by x and y, on a scale that diverges from
    0, no effect, and stops at plus and minus `domain`. y runs in the order the rows first give it."""
    rows, specs = got[op], []
    for p in fig["panels"]:
        z = p.get("z", fig.get("z"))
        r = select(rows, {**fig.get("where", {}), **p.get("where", {})})
        vals = [dict(x=int(x), y=str(int(y)) if isinstance(y, float) else str(y), z=float(v)) for x, y, v in zip(r[fig["x"]], r[fig["y"]], r[z])]
        ys = list(dict.fromkeys(v["y"] for v in vals))
        specs.append({
            "title": {"text": p["title"], "anchor": "start", "fontSize": 13}, "data": {"values": vals}, "mark": "rect",
            "width": {"step": 12}, "height": {"step": 11 if len(ys) > 30 else 16},
            "encoding": {"x": {"field": "x", "type": "ordinal", "title": fig["x_title"]},
                         "y": {"field": "y", "type": "ordinal", "sort": ys, "title": fig.get("y_title"), "axis": {"labelLimit": 220}},
                         "color": {"field": "z", "type": "quantitative", "title": fig["z_title"],
                                   "scale": {"scheme": "redblue", "domainMid": 0, "domain": [-fig["domain"], fig["domain"]], "clamp": True}},
                         "tooltip": [{"field": "y", "title": fig["y"]}, {"field": "x", "title": fig["x"]},
                                     {"field": "z", "title": z, "format": ".3f"}]}})
    return chart({"title": fig["mark"], "hconcat": specs, "spacing": 32, "resolve": {"scale": {"color": "shared"}}})


def checkpoints(fig, got, op):
    """Panels stacked over one x axis, Olmo 3's checkpoints in training order. A panel with series draws, per
    series, the share of each checkpoint's rows whose count column holds the series' answers (hollow where fewer
    than `few` rows); a panel with y draws that column, one line per value of its color column. A segment of xs that
    does not join starts lines of its own. Dashed rules mark each panel's references."""
    labels, place, branch = [], {}, 0
    for s, seg in enumerate(fig["xs"]):
        branch += bool(s) and not seg.get("join", True)
        for v, label in seg["points"]:
            labels.append(label)
            place[v] = (label, branch)
    shown = {"field": "checkpoint", "type": "ordinal", "scale": {"domain": labels}, "axis": {"labelAngle": -40, "title": None}}
    hidden = {**shown, "axis": {"labels": False, "ticks": False, "title": None, "domain": False}}
    panels = []
    for i, p in enumerate(fig["panels"]):
        rows, vals = got[p.get("op", op)], []
        rows = select(rows[rows[fig["x"]].isin(list(place))], p.get("where", {}))
        if "series" in p:
            for sr in p["series"]:
                for v, r in select(rows, sr.get("where", {})).groupby(fig["x"], sort=False):
                    k = int(r[p["count"]].isin(sr["value"]).sum())
                    vals.append(dict(checkpoint=place[v][0], model=v, line=sr["title"], value=k / len(r), count=k, n=len(r),
                                     branch=place[v][1], hollow=len(r) < fig.get("few", 0)))
            lines, colours, form = [sr["title"] for sr in p["series"]], SERIES, ".0%"
        else:
            for v, c, y in zip(rows[fig["x"]], rows[p["color"]], rows[p["y"]]):
                vals.append(dict(checkpoint=place[v][0], model=v, line=c, value=float(y), branch=place[v][1], hollow=False))
            lines = [c for c in FORMATS if any(v["line"] == c for v in vals)]
            colours, form = [FORMATS[c] for c in lines], ".2f"
        y = {"field": "value", "type": "quantitative", "title": p.get("y_title"),
             "axis": {"format": "%"} if form == ".0%" else {}, "scale": {"domain": p["domain"]} if "domain" in p else {}}
        enc = {"x": shown if i == len(fig["panels"]) - 1 else hidden, "y": y,
               "color": {"field": "line", "type": "nominal", "title": p.get("legend"), "scale": {"domain": lines, "range": colours[:len(lines)]},
                         "legend": {"orient": "right", "labelLimit": 360}},
               "tooltip": [{"field": "checkpoint"}, {"field": "model"}, {"field": "line"}, {"field": "value", "format": form},
                           *([{"field": "count"}, {"field": "n"}] if "series" in p else [])]}
        dot = lambda hollow: {"transform": [{"filter": f"{'' if hollow else '!'}datum.hollow"}], "encoding": enc,
                              "mark": {"type": "point", "filled": not hollow, "size": 50, "strokeWidth": 2, "opacity": 1}}
        panels.append({"title": {"text": p["title"], "anchor": "start", "fontSize": 13}, "width": 860, "height": p.get("height", 140),
                       "data": {"values": vals},
                       "layer": [{"data": {"values": [{"y": v} for v in p.get("refs", [])]},
                                  "mark": {"type": "rule", "strokeDash": [4, 4], "color": "#9aa0a6"},
                                  "encoding": {"y": {"field": "y", "type": "quantitative"}}},
                                 {"mark": {"type": "line", "strokeWidth": 2}, "encoding": {**enc, "detail": {"field": "branch"}}},
                                 dot(False), dot(True)]})
    return chart({"title": fig["mark"], "vconcat": panels, "spacing": 22,
                  "resolve": {"scale": {"color": "independent", "y": "independent"}, "legend": {"color": "independent"}}})


DRAW = dict(sankey=sankey, heatmap=heatmap, checkpoints=checkpoints)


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
            parts = needs(fig, op)
            head = [h2(fig["title"]), *map(h2, fig.get("said", []))]
            have = lambda o: set(pq.read_schema(f"{latest[input, o][1]}/rows.parquet").names) & set(latest[input, o][0]["columns"])
            lack = {o: c - have(o) if (input, o) in latest else c for o, c in parts.items()}
            if any(lack.values()):
                drawn.append((fig, "".join(head) + h2("Not drawn: " + "; ".join(
                    f"the latest run of scripts/{o}.py has no {', '.join(sorted(c))}" for o, c in lack.items() if c) + ".")))
                continue
            got = {o: pd.read_parquet(f"{latest[input, o][1]}/rows.parquet", columns=sorted(c)) for o, c in parts.items()}
            drawn.append((fig, "".join(head) + DRAW[fig["kind"]](fig, got, op)))
            for o, need in parts.items():
                orec, path = latest[input, o][0], os.path.relpath(latest[input, o][1], root)
                run, script = orec["run"], f"scripts/{o}.py"
                at = (f'<a href="https://github.com/{REPO}/blob/{run.split("-")[-1]}/{script}">{script}</a>'
                      if run != "uncommitted" else script)
                files = ([f'<a href="{hf}/tree/main/{path}">{escape(path)}</a>', f'<a href="{hf}/blob/main/{path}/rows.parquet">rows.parquet</a>']
                         if run != "uncommitted" else [escape(f"{path} (uncommitted, out/)"), ""])
                runs.append([str(fig["question"]), escape(fig["title"]), at, *files])
                for c in sorted(need):
                    a = orec["columns"][c]
                    cols[c, o] = [f"<code>{escape(c)}</code>", escape(o),
                                  f'<a href="{link(a, run)}">{escape(a["name"])}</a>' if link(a, run) else escape(a["name"]),
                                  '<span class="changed">changed</span>' if changed(a, run) else "",
                                  "set by the script" if a["name"].startswith("scripts.") else escape(" ".join((a["doc"] or "").split()))]
    body = [f'<p><a href="https://github.com/{REPO}">code</a> · <a href="{hf}">data</a></p>', f"<h1>{escape(LEDE)}</h1>", h2(SCOPE)]
    for q, t in QUESTIONS.items():
        body.append(f'<h1 class="q">Question {q}: {escape(t)}</h1>')
        body += [h for f, h in sorted([x for x in drawn if x[0].get("question") == q], key=lambda x: x[0].get("place", 0))]
    body += ['<h1 class="q">Where each figure comes from</h1>', h2("Each figure is drawn from the rows of its scripts' latest runs."),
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

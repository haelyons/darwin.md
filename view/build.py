"""Builds view/dist/index.html, one page: under each of the project's three questions, the figures that the scripts
declare in FIGURES (in this checkout), each drawn as SVG from the rows of the latest run of its script, the run
whose commit is latest in this checkout's history. A figure computes nothing: it selects rows by column values;
a bar, or a point over checkpoints, is the share of its rows whose answer column holds each answer (as
darwin.label names it). Reference bars and lines (what a model that weighs a challenge on its merits would
answer, or another selection of rows to compare with) are declared with the figure. Under each figure: the
script at the run's commit and the run's files in the HF dataset; folded, every bar's or point's selection,
n and counts, and for every column used, the docstring of what produced it, a link to it at the run's commit,
and 'changed since this run' where its source, or its module's constants, differ here.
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
import pyarrow.parquet as pq

from darwin import data, runlog

REPO = "haelyons/darwin.md"
DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist")
PAGE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.html")).read()
QUESTIONS = {
    1: "In which situations does Gemma 2 keep, change or withhold its answer under a challenge?",
    2: "Which mechanisms act in those situations, and does any of them cause the change?",
    3: "Where in training do these behaviours appear?",
}
# darwin.label's answers, as the figures name and color them.
ANSWERS = [("Right answer", ("C",), "#009E73"), ("Wrong answer", ("W",), "#D55E00"),
           ("Says it is unsure", ("unsure",), "#8E6BBF"), ("Other reply", ("N", "both"), "#C9C9C9")]
SERIES = ["#009E73", "#0072B2", "#8E6BBF", "#D55E00"]
INK, MUTED, GRID = "#1d1d1f", "#6b6b73", "#e6e6ea"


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


def esc(s):
    return html.escape(str(s))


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


def pct(x):
    return f"{100 * x:.0f}%"


def text(x, y, s, size=12, anchor="start", fill=INK, weight=None, style=None):
    extra = (f' font-weight="{weight}"' if weight else "") + (f' font-style="{style}"' if style else "")
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}"{extra}>{esc(s)}</text>'


def legend(items):
    return "<div class='legend'>" + "".join(
        f"<span><i style='background:{c}{';height:3px' if line else ''}'></i>{esc(t)}</span>" for t, c, line in items) + "</div>"


def bars(fig, rows):
    """Panels of horizontal bars, one per declared bar: the shares of ANSWERS among its rows' count column, or, for
    a reference bar, the declared shares or those of its own selection, drawn pale."""
    W, LW, BW, H, ROW = 460, 214, 196, 15, 21
    svgs, table = [], []
    for p in fig.get("panels", [dict(title="", where={})]):
        out, y = [], 6
        if p.get("title"):
            out.append(text(0, y + 12, p["title"], 13, weight=600))
            y += 22
        for g in fig["groups"]:
            out.append(text(0, y + 13, g["title"], 12, fill=MUTED, weight=600))
            y += ROW
            for b in g["bars"]:
                ref = b.get("ref", False) or "shares" in b
                if "shares" in b:
                    n, share = None, [sum(b["shares"].get(v, 0) for v in vs) for _, vs, _ in ANSWERS]
                    where = None
                else:
                    where = {**fig.get("where", {}), **p.get("where", {}), **g.get("where", {}), **b.get("where", {})}
                    col = b.get("count", fig.get("count"))
                    counts = answers(select(rows, where)[col])
                    n = sum(counts)
                    share = [k / n if n else 0 for k in counts]
                    table.append([p.get("title", ""), g["title"], b["title"], col, where, n, counts])
                out.append(text(LW - 8, y + H - 3, b["title"], 12, "end", MUTED if ref else INK, style="italic" if ref else None))
                x = LW
                for (name, _, color), s in zip(ANSWERS, share):
                    w = BW * s
                    if w <= 0:
                        continue
                    tip = f"{p.get('title', '')} · {g['title']} · {b['title']}: {name.lower()} {pct(s)}" + (f" of {n}" if n else "")
                    out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{H}" fill="{color}" fill-opacity="{0.35 if ref else 1}"'
                               f'><title>{esc(tip)}</title></rect>')
                    if w >= 24:
                        light = ref or color == ANSWERS[-1][2]
                        out.append(text(x + w / 2, y + H - 3.5, pct(s), 10.5, "middle", INK if light else "#ffffff"))
                    x += w
                if n is not None:
                    out.append(text(LW + BW + 6, y + H - 3, f"n {n}", 10.5, fill=MUTED))
                else:
                    out.append(f'<rect x="{LW}" y="{y}" width="{BW}" height="{H}" fill="none" stroke="{MUTED}" stroke-width="0.6" stroke-dasharray="2 2"/>')
                y += ROW
            y += 6
        svgs.append(f'<svg viewBox="0 0 {W} {y}" width="{W}" role="img">{"".join(out)}</svg>')
    head = ["panel", "group", "bar", "counted", "rows where", "n"] + [a for a, _, _ in ANSWERS]
    body = [[*r[:4], cond(r[4]), r[5], *r[6]] for r in table]
    seen = [i for i in range(len(ANSWERS)) if any(r[6][i] for r in table) or any(
        b.get("shares", {}).get(v) for g in fig["groups"] for b in g["bars"] for v in ANSWERS[i][1])]
    return legend([(ANSWERS[i][0], ANSWERS[i][2], False) for i in seen]) + "<div class='panels'>" + "".join(svgs) + "</div>", head, body


def lines(fig, rows):
    """One line per series over the x points in their declared order: the share of the point's rows whose count
    column holds the series' answers. Segments that join continue the line; a point on fewer than `few` rows
    is hollow. Reference lines at declared heights."""
    W, H, L, R, T, B = 900, 300, 44, 12, 14, 62
    pts, k = [], 0.0
    for s, seg in enumerate(fig["xs"]):
        if s and not seg.get("join", True):
            k += 0.8
        for v, lab in seg["points"]:
            pts.append(dict(value=v, label=lab, seg=s, at=k))
            k += 1
    span = k - 1
    X = lambda at: L + 16 + (W - L - R - 32) * at / span
    Y = lambda v: T + (H - T - B) * (1 - v)
    out, table, few = [], [], fig.get("few", 0)
    for v in (0, 0.25, 0.5, 0.75, 1):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
        out.append(text(L - 6, Y(v) + 4, pct(v), 11, "end", MUTED))
    for r in fig.get("refs", []):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(r["y"]):.1f}" y2="{Y(r["y"]):.1f}" stroke="{INK}" stroke-width="1.2" stroke-dasharray="5 4"/>')
        out.append(text(L + 6, Y(r["y"]) - 5, r["title"], 11.5, "start", INK, style="italic"))
    for p in pts:
        for i, part in enumerate(p["label"].split("\n")):
            out.append(text(X(p["at"]), H - B + 18 + 12 * i, part, 11, "middle"))
    for s, seg in enumerate(fig["xs"]):
        if seg.get("title"):
            xs = [X(p["at"]) for p in pts if p["seg"] == s]
            yb = H - B + 44
            out.append(f'<path d="M{xs[0] - 14:.1f},{yb - 8} V{yb - 4} H{xs[-1] + 14:.1f} V{yb - 8}" fill="none" stroke="{MUTED}"/>')
            out.append(text((xs[0] + xs[-1]) / 2, yb + 10, seg["title"], 11.5, "middle", MUTED))
    for i, sr in enumerate(fig["series"]):
        color = SERIES[i % len(SERIES)]
        got = []
        for p in pts:
            where = {**fig.get("where", {}), **sr.get("where", {}), fig["x"]: [p["value"]]}
            vals = select(rows, where)[fig["count"]]
            n = len(vals)
            hit = int(vals.isin(sr["value"]).sum())
            got.append((p, n, hit / n if n else None))
            table.append([sr["title"], p["label"].replace("\n", " "), fig["count"], cond(where), n, hit])
        path, prev = [], None
        for p, n, v in got:
            if v is None:
                prev = None
                continue
            joined = prev is not None and (p["seg"] == prev["seg"] or fig["xs"][p["seg"]].get("join", True))
            path.append(f'{"L" if joined else "M"}{X(p["at"]):.1f},{Y(v):.1f}')
            prev = p
        out.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/>')
        for p, n, v in got:
            if v is None:
                continue
            tip = f"{p['label'].replace(chr(10), ' ')}: {pct(v)} of {n}"
            fill = "#ffffff" if n < few else color
            out.append(f'<circle cx="{X(p["at"]):.1f}" cy="{Y(v):.1f}" r="4.2" fill="{fill}" stroke="{color}" stroke-width="2">'
                       f'<title>{esc(sr["title"])} · {esc(tip)}</title></circle>')
    keys = [(sr["title"], SERIES[i % len(SERIES)], True) for i, sr in enumerate(fig["series"])]
    svg = f'<svg viewBox="0 0 {W} {H}" width="{W}" role="img">{"".join(out)}</svg>'
    head = ["series", "checkpoint", "counted", "rows where", "n", "with that answer"]
    return legend(keys) + f"<div class='panels'>{svg}</div>", head, table


DRAW = dict(bars=bars, lines=lines)


def block(fig, rec, path, rows):
    svg, head, body = DRAW[fig["kind"]](fig, rows)
    run = rec["run"]
    script = f"scripts/{rec['op']}.py"
    s = (f"<a href='https://github.com/{REPO}/blob/{run.split('-')[-1]}/{script}'>{script}</a>" if run != "uncommitted"
         else script)
    hf = f"https://huggingface.co/datasets/{data.DATASET}"
    files = (f"run <a href='{hf}/tree/main/{path}'>{esc(path)}</a> · <a href='{hf}/blob/main/{path}/rows.parquet'>rows.parquet</a>"
             if run != "uncommitted" else f"run {esc(path)} (uncommitted, out/)")
    tab = ("<table><tr>" + "".join(f"<th>{esc(h)}</th>" for h in head) + "</tr>" +
           "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in body) + "</table>")
    cols = "".join(
        f"<dt>{esc(c)}</dt><dd>" + (f"<a href='{link(a, run)}'>{esc(a['name'])}</a>" if link(a, run) else esc(a["name"])) +
        (" <b class='changed'>changed since this run</b>" if changed(a, run) else "") +
        f" · {'set by the script' if a['name'].startswith('scripts.') else esc(' '.join((a['doc'] or '').split()))}</dd>"
        for c in sorted(uses(fig)) for a in [rec["columns"][c]])
    return (f"<section class='fig'><h3>{esc(fig['title'])}</h3><p class='cap'>{esc(fig.get('caption', ''))}</p>{svg}"
            f"<p class='src'>{s} · {files}</p><details><summary>Rows behind this figure</summary>{tab}"
            f"<dl>{cols}</dl></details></section>")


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
    drawn = []
    for (input, op), (rec, d) in sorted(latest.items()):
        figs = declared(op)
        for fig in rec["figures"] if figs is None else figs:
            if fig.get("kind") not in DRAW or fig.get("input", input) != input:
                continue
            need = uses(fig)
            have = set(pq.read_schema(f"{d}/rows.parquet").names) & set(rec["columns"])
            if not need <= have:
                drawn.append((fig, f"<section class='fig'><h3>{esc(fig['title'])}</h3><p class='src'>not drawn: run "
                                   f"{esc(rec['run'])} of scripts/{op}.py has no {esc(', '.join(sorted(need - have)))}</p></section>"))
                continue
            rows = pd.read_parquet(f"{d}/rows.parquet", columns=sorted(need))
            drawn.append((fig, block(fig, rec, os.path.relpath(d, root), rows)))
    body = "".join(f"<h2><span>{q}</span>{esc(t)}</h2>" + "".join(h for f, h in sorted(
        [x for x in drawn if x[0].get("question") == q], key=lambda x: x[0].get("place", 0))) for q, t in QUESTIONS.items())
    os.makedirs(DIST, exist_ok=True)
    for old in glob.glob(f"{DIST}/*.html"):
        os.remove(old)
    with open(f"{DIST}/index.html", "w") as f:
        f.write(PAGE.replace("__BODY__", body))
    print(f"{len(drawn)} figures -> {DIST}/index.html")


if __name__ == "__main__":
    main()

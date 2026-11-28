"""One record per run, and where every column of its rows comes from.

A run is one operation on one input at one commit: out/<input>/<op>/<date>-<commit>/, holding
  run.json      question (the script's docstring), argv, models, package versions, seconds by stage, peak
                memory, notes, figures (the script's FIGURES), and for every column the function or script
                that produced it: dotted name, file, lines, docstring and sha1 of its source.
  rows.parquet  the rows; a column not registered with Log.columns is refused.
python -m darwin.runlog   writes out/runs.jsonl, one row per committed run, keeping rows already there.
"""

import argparse
import glob
import hashlib
import inspect
import json
import os
import resource
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib.metadata import version

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run():
    """The run's name from COMMIT. Where the checkout has .git (not on the launched machine), only if
    COMMIT names HEAD and the tree is clean; else uncommitted."""
    if not os.path.exists(f"{ROOT}/COMMIT"):
        return "uncommitted"
    name = open(f"{ROOT}/COMMIT").read().strip()
    if os.path.exists(f"{ROOT}/.git"):
        git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        if git("log", "-1", "--format=%cd-%h", "--date=format:%Y%m%d") != name or git("status", "--porcelain"):
            return "uncommitted"
    return name


RUN = _run()


def where(obj):
    """Dotted name, repo-relative file, first and last line, docstring and source sha1 of a function, or of
    a whole script when given its module. A decorated function is followed to the function it wraps."""
    obj = inspect.unwrap(obj)
    file = os.path.relpath(inspect.getsourcefile(obj), ROOT)
    if inspect.ismodule(obj):
        src = open(f"{ROOT}/{file}").read()
        name, lines = file[:-3].replace("/", "."), [1, src.count("\n")]
    else:
        src_lines, a = inspect.getsourcelines(obj)
        src = "".join(src_lines)
        name, lines = f"{file[:-3].replace('/', '.')}.{obj.__qualname__}", [a, a + len(src_lines) - 1]
    return dict(name=name, file=file, lines=lines, doc=inspect.getdoc(obj), sha=hashlib.sha1(src.encode()).hexdigest()[:12])


def start(script, doc, input):
    """Parses --limit (first n items) and --models (names to keep, comma-separated) and opens the run."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--models")
    a = ap.parse_args()
    return Log(os.path.basename(script)[:-3], input, doc, a.limit, a.models)


class Log:
    def __init__(self, op, input, doc, limit, models):
        self.t0, self.limit, self.only = time.time(), limit, models.split(",") if models else None
        self.dir = f"{ROOT}/out/{input}/{op}/{RUN}"
        os.makedirs(self.dir, exist_ok=True)
        self.rec = dict(
            op=op, input=input, run=RUN, question=" ".join(doc.split()), argv=sys.argv, models=[], columns={},
            figures=[], stages={}, notes={}, versions={p: version(p) for p in ("torch", "transformers")},
            gpu_type=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        )

    def models(self, names):
        """The models of the script that --models keeps, recorded."""
        self.rec["models"] = [n for n in names if not self.only or n.split("/")[-1] in self.only]
        return self.rec["models"]

    def columns(self, **anchors):
        """Registers each column to the function, or the script module, that produces it."""
        self.rec["columns"].update({k: where(v) for k, v in anchors.items()})

    def figures(self, figs):
        self.rec["figures"] = figs

    @contextmanager
    def stage(self, name):
        t = time.time()
        yield
        self.rec["stages"][name] = self.rec["stages"].get(name, 0.0) + time.time() - t
        self.write()

    def note(self, **kw):
        self.rec["notes"].update(kw)
        self.write()

    def rows(self, df):
        bad = set(df.columns) - set(self.rec["columns"])
        assert not bad, f"unregistered columns: {sorted(bad)}"
        df.to_parquet(f"{self.dir}/rows.parquet", index=False)
        self.rec["n_rows"] = len(df)
        self.write()

    def write(self):
        r = self.rec
        r["seconds"] = time.time() - self.t0
        r["peak_host_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        r["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
        with open(f"{self.dir}/run.json", "w") as f:
            json.dump(r, f, indent=1, default=str)


def index():
    rows = []
    for p in sorted(glob.glob(f"{ROOT}/out/*/*/*/run.json")):
        r = json.load(open(p))
        if r["run"] == "uncommitted":
            continue
        rows.append(dict(path=os.path.relpath(os.path.dirname(p), f"{ROOT}/out"), **{k: r.get(k) for k in (
            "op", "input", "run", "question", "models", "gpu_type", "seconds", "peak_gpu_gb", "n_rows", "notes")}))
    if os.path.exists(f"{ROOT}/out/runs.jsonl"):
        new = {r["path"] for r in rows}
        rows = [r for r in map(json.loads, open(f"{ROOT}/out/runs.jsonl")) if r["path"] not in new] + rows
    with open(f"{ROOT}/out/runs.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


if __name__ == "__main__":
    index()

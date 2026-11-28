"""Writes a full-page PNG of the latest run page of each operation and input in view/dist/ (python -m
view.build first) to the repo root as <input>-<op>-<run>.png, removes the root PNGs of older runs, and
writes README.md to show them, newest first. The latest run is the one whose commit is latest in this
checkout's history. Chrome is $CHROME, else Playwright's headless shell.
python -m view.snapshot
"""

import glob
import os
import re
import subprocess

from darwin import runlog

DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist")
WIDTH = 1500


def chrome():
    return os.environ.get("CHROME") or sorted(glob.glob(os.path.expanduser(
        "~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))[-1]


def shoot(page, png):
    """The page's rendered height (page.html records it), then a screenshot that tall."""
    base = [chrome(), "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=20000"]
    dom = subprocess.run(base + [f"--window-size={WIDTH},1000", "--dump-dom", f"file://{page}"],
                         capture_output=True, text=True, check=True).stdout
    height = int(re.search(r'data-height="(\d+)"', dom).group(1))
    subprocess.run(base + [f"--window-size={WIDTH},{height}", f"--screenshot={png}", f"file://{page}"],
                   capture_output=True, check=True)


def main():
    order = subprocess.run(["git", "rev-list", "--abbrev-commit", "--abbrev=7", "HEAD"], capture_output=True,
                           text=True, check=True, cwd=runlog.ROOT).stdout.split()
    age = lambda run: next((i for i, c in enumerate(order) if run.endswith(c)), len(order))
    latest = {}
    for p in glob.glob(f"{DIST}/*-*-*-*.html"):
        input, op, run = re.match(r"(.+?)-(s_[a-z_]+)-(.+)\.html", os.path.basename(p)).groups()
        if run != "uncommitted" and ((input, op) not in latest or age(run) < age(latest[(input, op)][0])):
            latest[(input, op)] = (run, p)
    keep = []
    for (input, op), (run, p) in sorted(latest.items(), key=lambda kv: age(kv[1][0])):
        png = f"{input}-{op}-{run}.png"
        shoot(p, f"{runlog.ROOT}/{png}")
        keep.append(png)
    for old in glob.glob(f"{runlog.ROOT}/*.png"):
        if os.path.basename(old) not in keep:
            os.remove(old)
    with open(f"{runlog.ROOT}/README.md", "w") as f:
        f.write("".join(f"![{png[:-4]}]({png})\n\n" for png in keep))
    print(keep)


if __name__ == "__main__":
    main()

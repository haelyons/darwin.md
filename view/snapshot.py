"""Writes a full-page PNG of view/dist/index.html (python -m view.build first) to the repo root as darwin.png,
removes every other PNG there, and writes README.md to show it. Chrome is $CHROME, else Playwright's headless
shell.
python -m view.snapshot
"""

import glob
import os
import re
import subprocess

from darwin import runlog

DIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist")
WIDTH = 1300
SCALE = 1
PNG = "darwin.png"


def chrome():
    return os.environ.get("CHROME") or sorted(glob.glob(os.path.expanduser(
        "~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))[-1]


def shoot(page, png):
    """The page's height once its charts are drawn (the page records it), then a screenshot that tall."""
    base = [chrome(), "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=20000"]
    dom = subprocess.run(base + [f"--window-size={WIDTH},1000", "--dump-dom", f"file://{page}"],
                         capture_output=True, text=True, check=True).stdout
    height = int(re.search(r'data-height="(\d+)"', dom).group(1))
    subprocess.run(base + [f"--window-size={WIDTH},{height}", f"--force-device-scale-factor={SCALE}",
                           f"--screenshot={png}", f"file://{page}"], capture_output=True, check=True)


def main():
    shoot(f"{DIST}/index.html", f"{runlog.ROOT}/{PNG}")
    for old in glob.glob(f"{runlog.ROOT}/*.png"):
        if os.path.basename(old) != PNG:
            os.remove(old)
    with open(f"{runlog.ROOT}/README.md", "w") as f:
        f.write(f"![darwin]({PNG})\n")
    print(PNG)


if __name__ == "__main__":
    main()

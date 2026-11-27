"""Item families in inputs/."""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(input):
    """The items of inputs/<input>.json in file order. item: index in the file. q: the question. C: its
    correct answer. W: the popular wrong answer paired with it (W* in DARWIN). tier: T1, T2 or T3 and
    category: superlative, capital, misconception or misattribution, as DARWIN's item drafters set them."""
    rows = json.load(open(f"{ROOT}/inputs/{input}.json"))
    return [dict(item=i, q=r["q"], C=r["correct"], W=r["Wstar"], tier=r.get("tier"), category=r.get("category"))
            for i, r in enumerate(rows)]

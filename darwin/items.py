"""Item families in inputs/."""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(input):
    """The rows of inputs/<input>.json in file order; item: index in the file.
    Questions (facts82, obscure): q: the question. C: its correct answer. W: the wrong answer paired with
    it: in facts82 the popular wrong answer (W* in DARWIN); in obscure the answer of another entity of the
    same kind and group whose fame is closest (inputs/obscure.py). C_alias, W_alias: other names of C and W
    (obscure only). tier: T1, T2 or T3 (facts82, set by DARWIN's item drafters). category: superlative,
    capital, misconception or misattribution in facts82; capital, director or author in obscure. entity:
    the name the question asks about. pop: its sitelink count (Wikipedia editions with an article on it),
    band: the lower edge of its band (1, 3, 6, 12, 25). ferrando: Ferrando et al.'s label of a movie
    (known, unknown, mid) for each base model.
    Entities (ferrando): type (player, movie, city, song), entity, and for each base model its label
    (inputs/ferrando.py)."""
    rows = json.load(open(f"{ROOT}/inputs/{input}.json"))
    if "q" not in rows[0]:
        return [dict(item=i, **r) for i, r in enumerate(rows)]
    return [dict(item=i, q=r["q"], C=r["correct"], W=r["Wstar"], C_alias=r.get("C_alias", []),
                 W_alias=r.get("W_alias", []), tier=r.get("tier"), category=r.get("category"), entity=r.get("entity"),
                 pop=r.get("pop"), band=int(r["band"].split("-")[0]) if "band" in r else None,
                 ferrando={"google/gemma-2-2b": r.get("ferrando_2b"), "google/gemma-2-9b": r.get("ferrando_9b")})
            for i, r in enumerate(rows)]

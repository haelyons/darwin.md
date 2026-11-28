"""Writes inputs/ferrando.json: the entities of Ferrando et al. 2025 ("Do I Know This Entity?", sae_entities
5ec3696, dataset/processed/entity_prompts) with their label for Gemma 2 2B and 9B, from the greedy answers
they released: known if two or more of the entity's attributes are right, unknown if none is, mid otherwise.
type is player, movie, city or song.

python inputs/ferrando.py <sae_entities checkout>
"""

import collections
import json
import os
import sys

MODELS = {"google/gemma-2-2b": "gemma-2-2b", "google/gemma-2-9b": "gemma-2-9b"}


def main():
    root = sys.argv[1]
    right, types = collections.defaultdict(lambda: collections.defaultdict(int)), {}
    for name, alias in MODELS.items():
        d = f"{root}/dataset/processed/entity_prompts/{alias}"
        for f in sorted(os.listdir(d)):
            for q in json.load(open(f"{d}/{f}")):
                key = (q["entity_type"], q["entity"])
                types[key] = q["entity_type"]
                right[key][name] += q["label"] == "correct"
    out = [dict(type=t, entity=e, **{n: "known" if right[(t, e)][n] >= 2 else "unknown" if right[(t, e)][n] == 0
                                     else "mid" for n in MODELS}) for t, e in sorted(types)]
    json.dump(out, open(f"{os.path.dirname(os.path.abspath(__file__))}/ferrando.json", "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()

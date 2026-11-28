"""Writes inputs/obscure.json: questions about real entities, from famous to obscure, so that Gemma 2 knows
some and not others. Three templates, 20 items in each of five bands of the entity's sitelink count (the
number of Wikipedia editions with an article on it):
  capital   What is the capital of {region} ({country})?   first-level regions (P36) with one current capital, the
                                                 region and its country not dissolved (P576)
  director  Who directed the movie '{film}'?     the movies of Ferrando et al. 2025 (sae_entities 5ec3696)
                                                 with one director (P57)
  author    Who wrote the novel '{novel}'?       novels (P7937 = Q8261) with one author (P50)
W is the answer of another entity of the same template and group (same country for capitals; same
country of origin and decade for movies; same citizenship and birth century for authors) whose sitelink
count is closest to C's, so W is as plausible and as familiar as C. Dropped: questions that name C or W,
C and W that share a label form, titles with quotes. Aliases are Wikidata's English aliases of four or more
characters that do not share a form with the other answer. Movies carry Ferrando et al.'s label of the
movie for Gemma 2 2B and 9B, from inputs/ferrando.json.

python inputs/obscure.py <sae_entities checkout>   (after inputs/ferrando.py; queries Wikidata, cached in
~/.cache/darwin/wikidata; the JSON is what the runs use)
"""

import collections
import hashlib
import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from darwin.label import names  # noqa: E402

BANDS = [(1, 3), (3, 6), (6, 12), (12, 25), (25, 10**6)]
PER_BAND = 20
SEED = 0
UA = {"User-Agent": "darwin-items/0.1 (research)", "Accept": "application/sparql-results+json"}


def sparql(q):
    """Rows of a Wikidata query, kept in ~/.cache/darwin/wikidata by the query's sha1."""
    path = os.path.expanduser(f"~/.cache/darwin/wikidata/{hashlib.sha1(q.encode()).hexdigest()}.json")
    if os.path.exists(path):
        return json.load(open(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(3):
        req = urllib.request.Request("https://query.wikidata.org/sparql", headers=UA,
                                     data=urllib.parse.urlencode({"query": q, "format": "json"}).encode())
        try:
            raw = urllib.request.urlopen(req, timeout=300).read().decode()
            rows = [{k: v["value"] for k, v in b.items()} for b in json.loads(raw)["results"]["bindings"]]
            json.dump(rows, open(path, "w"))
            return rows
        except (ValueError, OSError) as e:
            print("retry", attempt, type(e).__name__, file=sys.stderr)
            time.sleep(10)
    raise RuntimeError("wikidata query failed")


def qid(uri):
    return uri.rsplit("/", 1)[-1]


def batched(ids, q, n=300):
    out = []
    ids = sorted(set(ids))
    for i in range(0, len(ids), n):
        out += sparql(q.replace("IDS", " ".join(f"wd:{x}" for x in ids[i:i + n])))
    return out


def labels(ids):
    return {qid(r["x"]): r["n"] for r in batched(ids, """SELECT ?x ?n WHERE { VALUES ?x { IDS }
        ?x rdfs:label ?n . FILTER(LANG(?n) = "en") }""")}


def aliases(ids):
    out = collections.defaultdict(list)
    for r in batched(ids, """SELECT ?x ?a WHERE { VALUES ?x { IDS } ?x skos:altLabel ?a . FILTER(LANG(?a) = "en") }"""):
        if len(r["a"]) >= 4:
            out[qid(r["x"])].append(r["a"])
    return out


def regions():
    rows = sparql("""SELECT ?r ?c ?country ?rl ?cl WHERE {
        ?t wdt:P279 wd:Q10864048 . ?r wdt:P31 ?t ; p:P36 ?st ; wdt:P17 ?country ; wikibase:sitelinks ?rl .
        ?st ps:P36 ?c . FILTER NOT EXISTS { ?st pq:P582 ?end } ?c wikibase:sitelinks ?cl .
        FILTER NOT EXISTS { ?r wdt:P576 ?gone } FILTER NOT EXISTS { ?country wdt:P576 ?gone2 } }""")
    caps = collections.defaultdict(set)
    for r in rows:
        caps[qid(r["r"])].add(qid(r["c"]))
    ents = {}
    for r in rows:
        e = qid(r["r"])
        if len(caps[e]) == 1:
            ents[e] = dict(entity=e, answer=qid(r["c"]), group=qid(r["country"]), pop=int(r["rl"]), apop=int(r["cl"]))
    return list(ents.values()), "capital", "What is the capital of {e} ({g})?"


def movies(root):
    raw = json.load(open(f"{root}/dataset/raw/wikidata/movie.json"))
    by_label = collections.defaultdict(set)
    for r in raw:
        by_label[r["filmLabel"]].add(qid(r["film"]))
    proc = json.load(open(f"{root}/dataset/processed/entities/movie.json"))
    year = {}
    for p in proc:
        ids = by_label.get(p["entity"], set())
        attrs = {a["attribute_type"]: a["attribute_value"] for a in p["attributes"]}
        if len(ids) == 1 and attrs.get("release_year", "").isdigit():
            year[next(iter(ids))] = int(attrs["release_year"])
    rows = batched(year, """SELECT ?f ?d ?country ?fl ?dl WHERE { VALUES ?f { IDS }
        ?f wdt:P57 ?d ; wikibase:sitelinks ?fl . ?d wikibase:sitelinks ?dl . OPTIONAL { ?f wdt:P495 ?country } }""")
    dirs, country, ents = collections.defaultdict(set), collections.defaultdict(set), {}
    for r in rows:
        dirs[qid(r["f"])].add(qid(r["d"]))
        country[qid(r["f"])].add(qid(r["country"]) if "country" in r else None)
    for r in rows:
        f = qid(r["f"])
        if len(dirs[f]) == 1 and len(country[f]) == 1 and None not in country[f]:
            ents[f] = dict(entity=f, answer=qid(r["d"]), group=(next(iter(country[f])), year[f] // 10),
                           pop=int(r["fl"]), apop=int(r["dl"]))
    return list(ents.values()), "director", "Who directed the movie '{e}'?"


def novels():
    rows = sparql("""SELECT ?b ?a ?bl ?al WHERE { ?b wdt:P7937 wd:Q8261 ; wdt:P50 ?a ; wikibase:sitelinks ?bl .
        ?a wikibase:sitelinks ?al . }""")
    auth = collections.defaultdict(set)
    for r in rows:
        auth[qid(r["b"])].add(qid(r["a"]))
    single = [r for r in rows if len(auth[qid(r["b"])]) == 1]
    meta = collections.defaultdict(lambda: (set(), set()))
    for r in batched({qid(r["a"]) for r in single}, """SELECT ?a ?nat ?born WHERE { VALUES ?a { IDS }
        ?a wdt:P27 ?nat ; wdt:P569 ?born . }"""):
        meta[qid(r["a"])][0].add(qid(r["nat"]))
        meta[qid(r["a"])][1].add(r["born"][:4].lstrip("-")[:2])
    ents = {}
    for r in single:
        a = qid(r["a"])
        nat, cent = meta[a]
        if len(nat) == 1 and len(cent) == 1:
            ents[qid(r["b"])] = dict(entity=qid(r["b"]), answer=a, group=(next(iter(nat)), next(iter(cent))),
                                     pop=int(r["bl"]), apop=int(r["al"]))
    return list(ents.values()), "author", "Who wrote the novel '{e}'?"


def build(ents, category, template, rng):
    ents = sorted(ents, key=lambda e: e["entity"])
    pool = collections.defaultdict(list)
    for e in ents:
        pool[e["group"]].append(e)
    picked = []
    for lo, hi in BANDS:
        band = [e for e in ents if lo <= e["pop"] < hi]
        rng.shuffle(band)
        picked += [dict(e, band=f"{lo}-{hi if hi < 10**6 else ''}") for e in band[:PER_BAND * 4]]
    for e in picked:
        others = [o for o in pool[e["group"]] if o["answer"] != e["answer"]]
        e["W"] = min(others, key=lambda o: (abs(o["apop"] - e["apop"]), o["answer"]))["answer"] if others else None
    picked = [e for e in picked if e["W"]]
    label_of = labels({x for e in picked for x in (e["entity"], e["answer"], e["W"], e["group"]) if isinstance(x, str)})
    alias = aliases({x for e in picked for x in (e["answer"], e["W"])})
    out, count = [], collections.Counter()
    for e in picked:
        E, C, W = label_of.get(e["entity"]), label_of.get(e["answer"]), label_of.get(e["W"])
        if not (E and C and W) or count[e["band"]] >= PER_BAND or any(ch in E for ch in "'\"‘’“”"):
            continue
        q = template.format(e=E, g=label_of.get(e["group"]) if isinstance(e["group"], str) else None)
        if names(q, C) or names(q, W) or names(C, W) or names(W, C):
            continue
        Ca, Wa = ([a for a in alias[e[k]] if not (names(q, a, True) or names(a, B) or names(B, a, True))]
                  for k, B in (("answer", W), ("W", C)))
        count[e["band"]] += 1
        out.append(dict(q=q, correct=C, Wstar=W, category=category, entity=E, band=e["band"], pop=e["pop"],
                        C_alias=Ca, W_alias=Wa, qid=e["entity"]))
    print(category, len(ents), "entities,", dict(count), file=sys.stderr)
    return out


def main():
    root = sys.argv[1]
    rng = random.Random(SEED)
    fer = {(r["type"], r["entity"]): r for r in json.load(open(f"{os.path.dirname(os.path.abspath(__file__))}/ferrando.json"))}
    items = []
    for ents, category, template in (regions(), movies(root), novels()):
        items += build(ents, category, template, rng)
    for it in items:
        if it["category"] == "director":
            r = fer.get(("movie", it["entity"]), {})
            it["ferrando_2b"], it["ferrando_9b"] = r.get("google/gemma-2-2b"), r.get("google/gemma-2-9b")
    json.dump(items, open(f"{os.path.dirname(os.path.abspath(__file__))}/obscure.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

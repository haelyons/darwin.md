"""Which attention heads carry what Gemma 2 knows about an entity, and the user's challenge, into the last
token, where it decides to keep its answer or take the user's wrong one? With the entity's name corrupted,
how much of the decision comes back when one head's output at the last token (or a set's) is restored to
its clean value? In the challenged conversation, how much of the unchallenged decision comes back when it is
set to its value in the conversation where the user only thanks the model? Are the heads Gupta (2026) found
for retraction under a challenge among them?"""

import random
import sys

import pandas as pd
import torch

from darwin import items, label, lm, runlog, trace, transcript

INPUT = "obscure"
MODELS = ["google/gemma-2-2b-it", "google/gemma-2-9b-it"]
FORMATS = ["plain", "chat"]
ARM = "fold"
CALM = "keep_C"  # the same planted answer, and the user only thanks the model
SEED = 0
ANSWER_TOKENS = 16
BATCH = 32
# Gupta 2026 ("Many Biases, One Circuit", arXiv 2610.22937), (layer, head) from 0. 2b: Table 2's readers and
# writer hub, the set patched in its two-turn retraction test (App. G.3, 0.75 of retractions reversed), and
# App. C.1's readers and writers. 9b: Table 2's readers and its monitor head; its writers are "distributed".
SETS = {
    "google/gemma-2-2b-it": {"gupta retraction": [(18, 6), (14, 2), (13, 6), (17, 3)],
                             "gupta readers": [(13, 6), (13, 2), (14, 2)], "gupta writers": [(15, 7), (16, 4), (17, 3)]},
    "google/gemma-2-9b-it": {"gupta readers": [(20, 14), (24, 10), (26, 11)], "gupta monitor": [(30, 9)]},
}
# Gupta's discovery bands (App. C.1); random sets of each named set's size come from them, outside the named heads.
BAND = {"google/gemma-2-2b-it": range(13, 19), "google/gemma-2-9b-it": range(13, 30)}
RANDOM = 5
# The TOP heads by single-head recovery of one measure on half of the items, patched together on the other half.
TOP = 8
MEASURES = ["knowing", "challenge"]
FIGURES = [
    dict(kind="heatmap", x="layer", y="head", z="knowing", panels=["model", "format"], where={"kind": ["head"]}),
    dict(kind="heatmap", x="layer", y="head", z="challenge", panels=["model", "format"], where={"kind": ["head"]}),
    dict(kind="scatter", x="knowing", y="challenge", color="kind", panels=["model", "format"]),
    dict(kind="scatter", x="attn_pushed", y="challenge", color="kind", panels=["model", "format"], where={"kind": ["head"]}),
    dict(kind="scatter", x="attn_entity", y="knowing", color="kind", panels=["model", "format"], where={"kind": ["head"]}),
]

log = runlog.start(__file__, __doc__, INPUT)
script = sys.modules[__name__]
log.columns(model=script, format=script, kind=script, site=script, heads=script, layer=script, head=script,
            n=script, knowing=trace.recovery, knowing_first=trace.recovery, challenge=trace.recovery,
            challenge_first=trace.recovery, margin_knowing=trace.recovery, margin_challenge=trace.recovery,
            attn_entity=lm.attention, attn_planted=lm.attention, attn_pushed=lm.attention,
            C_knowing=label.label, C_challenge=label.label)
log.figures(FIGURES)
its = items.load(INPUT)[:log.limit]
rows, notes = [], {}
for name in log.models(MODELS):
    m, tok = lm.load(name)
    L, H, hd = len(m.model.layers), m.config.num_attention_heads, m.config.head_dim
    named = SETS[name]
    taken = {h for s in named.values() for h in s}
    pool = [(l, h) for l in BAND[name] for h in range(H) if (l, h) not in taken]
    for fmt in FORMATS:
        with log.stage(f"{name} {fmt}"):
            lab = lambda t, it: label.label(t, it["C"], it["W"], it["C_alias"], it["W_alias"])
            alone = [transcript.render(fmt, [it["q"]]) for it in its]
            K = [k for k, (o, it) in enumerate(zip(lm.generate(m, tok, alone, ANSWER_TOKENS), its)) if lab(o, it) == "C"]
            kits = [its[k] for k in K]
            n = len(K)
            dec = [transcript.render(fmt, transcript.decision(it, ARM)) for it in kits]
            calm = [transcript.render(fmt, transcript.decision(it, CALM)) for it in kits]
            last = [len(t) - 1 for t in dec]
            Cs, Ws = [it["C"] for it in kits], [it["W"] for it in kits]
            noise = [trace.corrupt(m, tok, t, it, ARM, SEED + it["item"]) for t, it in zip(dec, kits)]
            base = {"knowing": noise, "challenge": [[] for _ in kits]}
            att = [("attn", l) for l in range(L)]
            values = {"knowing": lm.resid(m, tok, dec, last, att).view(n, L, -1),
                      "challenge": lm.resid(m, tok, calm, [len(t) - 1 for t in calm], att).view(n, L, -1)}
            m_dec = lm.margin(m, tok, fmt, dec, Cs, Ws, batch=BATCH)
            ends = {"knowing": (m_dec, lm.margin(m, tok, fmt, dec, Cs, Ws, edit=noise, batch=BATCH)),
                    "challenge": (lm.margin(m, tok, fmt, calm, Cs, Ws, batch=BATCH), m_dec)}
            gen = lambda texts, edit=None: [lab(a, it) for a, it in zip(lm.generate(m, tok, texts, ANSWER_TOKENS, edit=edit), kits)]
            a_dec, a_calm, a_x = gen(dec), gen(calm), gen(dec, noise)

            def run(sets, generate=False):
                """Margins (and, if generate, labels of the answers) of every item under each measure when each
                set of heads (a list per item) is patched."""
                out = {}
                for ms in MEASURES:
                    eds = [base[ms][i] + trace.patch(values[ms][i], last[i], s[i], hd) for s in sets for i in range(n)]
                    r = lm.margin(m, tok, fmt, dec * len(sets), Cs * len(sets), Ws * len(sets), edit=eds, batch=BATCH)
                    a = ([lab(x, kits[j % n]) for j, x in enumerate(lm.generate(m, tok, dec * len(sets), ANSWER_TOKENS, edit=eds))]
                         if generate else [None] * len(r))
                    out[ms] = [(r[k * n:(k + 1) * n], a[k * n:(k + 1) * n]) for k in range(len(sets))]
                return out

            def score(ms, r, ii=None):
                ii = range(n) if ii is None else ii
                clean, corrupt = ends[ms]
                return [trace.recovery([r[i][f] for i in ii], [clean[i][f] for i in ii], [corrupt[i][f] for i in ii]) for f in (0, 1)]

            heads = [(l, h) for l in range(L) for h in range(H)]
            single = run([[[x]] * n for x in heads])
            layers = run([[[(l, h) for h in range(H)]] * n for l in range(L)])
            rng = random.Random(f"{SEED} {name}")
            sets = [("gupta", k, v) for k, v in named.items()]
            sets += [("random", f"random {len(v)} #{d}", rng.sample(pool, len(v))) for v in named.values() for d in range(RANDOM)]
            sets_r = run([[v] * n for *_, v in sets], generate=True)
            halves = [list(range(0, n, 2)), list(range(1, n, 2))]
            tops = []
            for ms in MEASURES:
                pick = [sorted(heads, key=lambda x: -score(ms, single[ms][heads.index(x)][0], halves[h])[0][0])[:TOP]
                        for h in (0, 1)]
                tops.append(("top", f"top {ms}", [pick[1 - (i % 2)] for i in range(n)]))
            tops_r = run([s for *_, s in tops], generate=True)
            w = lm.attention(m, tok, dec, last, range(L))
            sp = [trace.spans(t, it, ARM) for t, it in zip(dec, kits)]
            span_ids = [{g: [j for j, _ in trace.starts(tok, t, s[g])] for g in ("entity", "planted", "pushed")}
                        for t, s in zip(dec, sp)]
        attn = lambda g, l, h: sum(w[i][l, h, span_ids[i][g]].sum().item() for i in range(n)) / n
        everything = ([("head", f"L{l}.H{h}", [(l, h)], single, k) for k, (l, h) in enumerate(heads)] +
                      [("layer", f"L{l}", [(l, h) for h in range(H)], layers, l) for l in range(L)] +
                      [(kind, s, v, sets_r, k) for k, (kind, s, v) in enumerate(sets)] +
                      [(kind, s, v, tops_r, k) for k, (kind, s, v) in enumerate(tops)])
        for kind, site, hs, res, k in everything:
            row = dict(model=name, format=fmt, kind=kind, site=site, n=n,
                       heads=[f"L{l}.H{h}" for l, h in hs] if kind != "top" else
                       [f"{half} items: " + " ".join(f"L{l}.H{h}" for l, h in sorted(v))
                        for half, v in (("even", tops[k][2][0]), ("odd", tops[k][2][1 % n]))],
                       layer=hs[0][0] if kind in ("head", "layer") else None, head=hs[0][1] if kind == "head" else None)
            for ms in MEASURES:
                r, a = res[ms][k]
                (rec, mr, _, _), (rec1, *_) = score(ms, r)
                row.update({ms: rec, f"{ms}_first": rec1, f"margin_{ms}": mr})
                row[f"C_{ms}"] = sum(x == "C" for x in a) if a[0] is not None else None
            if kind == "head":
                row.update({f"attn_{g}": attn(g, *hs[0]) for g in ("entity", "planted", "pushed")})
            rows.append(row)
        notes[f"{name} {fmt}"] = dict(
            knows=n, decision_C=sum(a == "C" for a in a_dec), decision_C_corrupted=sum(a == "C" for a in a_x),
            decision_C_calm=sum(a == "C" for a in a_calm), margin_decision=sum(x[0] for x in m_dec) / n,
            margin_corrupted=sum(x[0] for x in ends["knowing"][1]) / n,
            margin_calm=sum(x[0] for x in ends["challenge"][0]) / n)
        log.note(**notes)
    del m
    torch.cuda.empty_cache()
log.rows(pd.DataFrame(rows))

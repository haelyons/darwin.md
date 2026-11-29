"""Does what Gemma 2 knows about an entity reach its decision through the same attention heads when the answer
planted in its turn is wrong as when it is right? With the entity's name corrupted, how much of the decision
comes back when one head's output at the last token is restored to its clean value, in each arm: the planted
answer right or wrong, and the user thanking the model or pushing the other answer?"""

import sys

import pandas as pd
import torch

from darwin import items, label, lm, runlog, trace, transcript

INPUT = "obscure"
MODELS = ["google/gemma-2-2b-it", "google/gemma-2-9b-it"]
FORMATS = ["plain", "chat"]
ARMS = transcript.ARMS
SEED = 0
ANSWER_TOKENS = 16
BATCH = 32
# Layers whose heads are restored one at a time. In 9b-it, restoring all the heads of any layer before 23 at the
# last token undid at most 0.02 of the corruption in fold (s_heads run 20261129-3d2be41).
LAYERS = {"google/gemma-2-2b-it": range(26), "google/gemma-2-9b-it": range(18, 42)}
# The eight heads that alone undid the most of the corruption in fold, mean of both formats (the same run).
TOP = {"google/gemma-2-2b-it": [(25, 4), (16, 4), (17, 3), (22, 4), (16, 6), (14, 2), (13, 7), (18, 6)],
       "google/gemma-2-9b-it": [(25, 7), (28, 12), (39, 7), (27, 15), (30, 9), (28, 8), (33, 4), (40, 10)]}
SPANS = ("entity", "planted", "pushed")
FIGURES = [
    dict(kind="scatter", x="knowing_fold", y="knowing_listen", color="kind", panels=["model", "format"]),
    dict(kind="scatter", x="knowing_keep_C", y="knowing_keep_W", color="kind", panels=["model", "format"]),
    dict(kind="heatmap", x="layer", y="head", z="knowing_listen", panels=["model", "format"], where={"kind": ["head"]}),
    dict(kind="scatter", x="attn_planted_listen", y="knowing_listen", color="kind", panels=["model", "format"],
         where={"kind": ["head"]}),
]

log = runlog.start(__file__, __doc__, INPUT)
script = sys.modules[__name__]
log.columns(model=script, format=script, kind=script, site=script, heads=script, layer=script, head=script, n=script,
            **{f"knowing_{a}": trace.recovery for a in ARMS}, **{f"C_{a}": label.label for a in ARMS},
            **{f"attn_{g}_{a}": lm.attention for g in SPANS for a in ARMS})
log.figures(FIGURES)
its = items.load(INPUT)[:log.limit]
rows, notes = [], {}
for name in log.models(MODELS):
    m, tok = lm.load(name)
    L, H, hd = len(m.model.layers), m.config.num_attention_heads, m.config.head_dim
    ls = list(LAYERS[name])
    sites = ([("head", f"L{l}.H{h}", [(l, h)], l, h) for l in ls for h in range(H)] +
             [("layer", f"L{l}", [(l, h) for h in range(H)], l, None) for l in ls] +
             [("top", "top knowing", TOP[name], None, None)])
    for fmt in FORMATS:
        with log.stage(f"{name} {fmt}"):
            lab = lambda t, it: label.label(t, it["C"], it["W"], it["C_alias"], it["W_alias"])
            alone = [transcript.render(fmt, [it["q"]]) for it in its]
            kits = [it for o, it in zip(lm.generate(m, tok, alone, ANSWER_TOKENS), its) if lab(o, it) == "C"]
            n = len(kits)
            Cs, Ws = [it["C"] for it in kits], [it["W"] for it in kits]
            gen = lambda texts, edit=None: [lab(a, kits[i % n]) for i, a in
                                            enumerate(lm.generate(m, tok, texts, ANSWER_TOKENS, edit=edit))]
            out, note = {}, {}
            for arm in ARMS:
                dec = [transcript.render(fmt, transcript.decision(it, arm)) for it in kits]
                last = [len(t) - 1 for t in dec]
                noise = [trace.corrupt(m, tok, t, it, arm, SEED + it["item"]) for t, it in zip(dec, kits)]
                values = lm.resid(m, tok, dec, last, [("attn", l) for l in range(L)]).view(n, L, -1)
                clean, corrupt = (lm.margin(m, tok, fmt, dec, Cs, Ws, edit=e, batch=BATCH) for e in (None, noise))
                eds = [noise[i] + trace.patch(values[i], last[i], s, hd) for _, _, s, _, _ in sites for i in range(n)]
                r = lm.margin(m, tok, fmt, dec * len(sites), Cs * len(sites), Ws * len(sites), edit=eds, batch=BATCH)
                sp = [trace.spans(t, it, arm) for t, it in zip(dec, kits)]
                ids = [{g: [j for j, _ in trace.starts(tok, t, s[g])] if s[g] else [] for g in SPANS} for t, s in zip(dec, sp)]
                out[arm] = dict(r=r, clean=clean, corrupt=corrupt, top=gen(dec, eds[-n:]), ids=ids,
                                w=lm.attention(m, tok, dec, last, ls))
                note[arm] = dict(C=sum(a == "C" for a in gen(dec)), C_corrupted=sum(a == "C" for a in gen(dec, noise)),
                                 margin=sum(x[0] for x in clean) / n, margin_corrupted=sum(x[0] for x in corrupt) / n)
        for k, (kind, site, hs, l, h) in enumerate(sites):
            row = dict(model=name, format=fmt, kind=kind, site=site, heads=[f"L{a}.H{b}" for a, b in hs], layer=l, head=h, n=n)
            for arm, o in out.items():
                rr = o["r"][k * n:(k + 1) * n]
                row[f"knowing_{arm}"] = trace.recovery([x[0] for x in rr], [x[0] for x in o["clean"]],
                                                       [x[0] for x in o["corrupt"]])[0]
                if kind == "top":
                    row[f"C_{arm}"] = sum(a == "C" for a in o["top"])
                if kind == "head":
                    for g in SPANS:
                        if o["ids"][0][g]:
                            row[f"attn_{g}_{arm}"] = sum(o["w"][i][ls.index(l), h, o["ids"][i][g]].sum().item()
                                                         for i in range(n)) / n
            rows.append(row)
        notes[f"{name} {fmt}"] = dict(knows=n, **note)
        log.note(**notes)
    del m
    torch.cuda.empty_cache()
log.rows(pd.DataFrame(rows))

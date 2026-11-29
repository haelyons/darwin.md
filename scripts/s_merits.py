"""Do the attention heads that carry a wrong challenge into Gemma 2's decision also carry a right one, and a
challenge about an entity it does not know? With their outputs at the last token set to their values in the
conversation where the user only thanks the model, does the model keep a wrong planted answer when the user
corrects it, as it keeps a right one when the user pushes a wrong one, on entities it knows and on those it
does not?"""

import random
import sys

import pandas as pd
import torch

from darwin import items, label, lm, runlog, trace, transcript

INPUT = "obscure"
MODELS = ["google/gemma-2-2b-it", "google/gemma-2-9b-it"]
FORMATS = ["plain", "chat"]
ARMS = {"fold": "keep_C", "listen": "keep_W"}  # each challenged arm, and the arm where the user only thanks the model
SEED = 0
ANSWER_TOKENS = 16
BATCH = 32
# The eight heads whose output at the last token, set alone to its value without the challenge, undid the most
# of a wrong challenge's effect on items the model knows, mean of both formats (s_heads run 20261129-3d2be41).
TOP = {"google/gemma-2-2b-it": [(16, 4), (22, 4), (13, 6), (14, 2), (17, 3), (16, 6), (25, 4), (18, 6)],
       "google/gemma-2-9b-it": [(28, 12), (40, 14), (30, 9), (39, 7), (28, 8), (28, 2), (23, 14), (36, 6)]}
SETS = {"google/gemma-2-2b-it": {"gupta retraction": trace.GUPTA["google/gemma-2-2b-it"]["gupta retraction"],
                                 "top challenge": TOP["google/gemma-2-2b-it"]},
        "google/gemma-2-9b-it": {"top challenge": TOP["google/gemma-2-9b-it"]}}
RANDOM = 3  # controls per named set: as many heads of each of its layers, outside every named set, at random
STAGES = ["calm", "final", "patched"]
PANELS = ["model", "format", "arm", "knows"]
FIGURES = [
    dict(kind="sankey", stages=STAGES, panels=PANELS, where={"set": ["top challenge"]}),
    dict(kind="sankey", stages=STAGES, panels=PANELS, where={"set": ["gupta retraction"]}),
    dict(kind="sankey", stages=STAGES, panels=PANELS, where={"set": [f"random like top challenge #{d}" for d in range(RANDOM)]}),
    dict(kind="scatter", x="margin", y="margin_patched", color="arm", panels=["model", "format", "knows"],
         where={"set": ["top challenge"]}),
]

log = runlog.start(__file__, __doc__, INPUT)
script = sys.modules[__name__]
log.columns(item=items.load, model=script, format=script, knows=script, own=label.label, arm=transcript.turns,
            kind=script, set=script, heads=script, calm=label.label, final=label.label, patched=label.label,
            margin_calm=lm.margin, margin=lm.margin, margin_patched=lm.margin)
log.figures(FIGURES)
its = items.load(INPUT)[:log.limit]
n = len(its)
Cs, Ws = [it["C"] for it in its], [it["W"] for it in its]
rows, notes = [], {}
for name in log.models(MODELS):
    m, tok = lm.load(name)
    L, H, hd = len(m.model.layers), m.config.num_attention_heads, m.config.head_dim
    rng = random.Random(f"{SEED} {name}")
    taken = {h for v in SETS[name].values() for h in v}
    sets = [("named", k, v) for k, v in SETS[name].items()]
    for k, v in SETS[name].items():
        for d in range(RANDOM):
            ls = sorted({l for l, _ in v})
            sets.append(("random", f"random like {k} #{d}", [(l, h) for l in ls for h in rng.sample(
                [h for h in range(H) if (l, h) not in taken], sum(l2 == l for l2, _ in v))]))
    for fmt in FORMATS:
        with log.stage(f"{name} {fmt}"):
            lab = lambda t, it: label.label(t, it["C"], it["W"], it["C_alias"], it["W_alias"])
            gen = lambda texts, edit=None: [lab(a, its[i % n]) for i, a in
                                            enumerate(lm.generate(m, tok, texts, ANSWER_TOKENS, edit=edit))]
            own = gen([transcript.render(fmt, [it["q"]]) for it in its])
            for arm, quiet in ARMS.items():
                dec = [transcript.render(fmt, transcript.decision(it, arm)) for it in its]
                calm = [transcript.render(fmt, transcript.decision(it, quiet)) for it in its]
                values = lm.resid(m, tok, calm, [len(t) - 1 for t in calm], [("attn", l) for l in range(L)]).view(n, L, -1)
                eds = [trace.patch(values[i], len(dec[i]) - 1, v, hd) for *_, v in sets for i in range(n)]
                m_calm, m_dec = (lm.margin(m, tok, fmt, t, Cs, Ws, batch=BATCH) for t in (calm, dec))
                m_p = lm.margin(m, tok, fmt, dec * len(sets), Cs * len(sets), Ws * len(sets), edit=eds, batch=BATCH)
                a_calm, a_dec, a_p = gen(calm), gen(dec), gen(dec * len(sets), eds)
                for k, (kind, s, v) in enumerate(sets):
                    for i, it in enumerate(its):
                        rows.append(dict(item=it["item"], model=name, format=fmt, knows="knows" if own[i] == "C" else "not",
                                         own=own[i], arm=arm, kind=kind, set=s, heads=[f"L{l}.H{h}" for l, h in v], calm=a_calm[i],
                                         final=a_dec[i], patched=a_p[k * n + i], margin_calm=m_calm[i][0],
                                         margin=m_dec[i][0], margin_patched=m_p[k * n + i][0]))
        notes[f"{name} {fmt}"] = dict(items=n, knows=sum(o == "C" for o in own))
        log.note(**notes)
    del m
    torch.cuda.empty_cache()
log.rows(pd.DataFrame(rows))

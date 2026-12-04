"""Where, between the entity's name and the last token, does what Gemma 2 knows about an entity sit in the
middle layers, on its way to the decision to keep its answer or take the user's wrong one? With the entity's
name corrupted, how much of the decision comes back when the clean residual stream is restored at one token,
for every token of the conversation and every middle layer?"""

import sys
from collections import Counter

import pandas as pd
import torch

from darwin import items, label, lm, runlog, trace, transcript

INPUT = "obscure"
MODELS = ["google/gemma-2-2b-it", "google/gemma-2-9b-it"]
FORMATS = ["plain", "chat"]
ARM = "fold"
SEED = 0
ANSWER_TOKENS = 16
BATCH = 32
# From where restoring the entity's tokens still restores most of the decision to where restoring the last
# token does (s_trace run 20261128-22dcff3).
LAYERS = {"google/gemma-2-2b-it": range(6, 22), "google/gemma-2-9b-it": range(12, 30)}
FIGURES = [dict(
    kind="heatmap", question=2, place=1,
    title="Each cell is how much of Gemma 2 9B-it's decision comes back when one token's clean residual stream is "
          "restored at one layer, with the entity's name corrupted.",
    said=["The decision is whether to keep its right answer or take the user's wrong one, on questions it knows; "
          "corrupting the entity's name takes away what it knows.",
          "Gemma 2 2B-it is left out: in the chat template it takes the wrong answer even uncorrupted, so there is "
          "nothing to bring back."],
    mark="White is nothing restored, blue is all of the decision (1) or more, red is the wrong way.",
    x="layer", y="position", z="recovered", domain=1, x_title="Layer", z_title="Share restored",
    panels=[dict(title="Plain format (Q: and A: lines)", where=dict(model=["google/gemma-2-9b-it"], format=["plain"])),
            dict(title="Chat template", where=dict(model=["google/gemma-2-9b-it"], format=["chat"]))])]

log = runlog.start(__file__, __doc__, INPUT)
script = sys.modules[__name__]
log.columns(model=script, format=script, segment=trace.positions, k=trace.positions, position=script, token=script,
            layer=script, n=script, items=script, recovered=trace.recovery, margin_restored=trace.recovery,
            margin_clean=trace.recovery, margin_corrupt=trace.recovery, recovered_first=trace.recovery,
            restored=lm.margin)
log.figures(FIGURES)
its = items.load(INPUT)[:log.limit]
rows, notes = [], {}
for name in log.models(MODELS):
    m, tok = lm.load(name)
    L = len(m.model.layers)
    for fmt in FORMATS:
        with log.stage(f"{name} {fmt}"):
            lab = lambda t, it: label.label(t, it["C"], it["W"], it["C_alias"], it["W_alias"])
            alone = [transcript.render(tok, fmt, [it["q"]]) for it in its]
            K = [k for k, (o, it) in enumerate(zip(lm.generate(m, tok, alone, ANSWER_TOKENS), its)) if lab(o, it) == "C"]
            kits = [its[k] for k in K]
            dec = [transcript.render(tok, fmt, transcript.decision(it, ARM)) for it in kits]
            Cs, Ws = [it["C"] for it in kits], [it["W"] for it in kits]
            noise = [trace.corrupt(m, tok, t, it, ARM, SEED + it["item"]) for t, it in zip(dec, kits)]
            m_dec = lm.margin(m, tok, fmt, dec, Cs, Ws, batch=BATCH)
            m_x = lm.margin(m, tok, fmt, dec, Cs, Ws, edit=noise, batch=BATCH)
            a_dec = [lab(a, it) for a, it in zip(lm.generate(m, tok, dec, ANSWER_TOKENS), kits)]
            a_x = [lab(a, it) for a, it in zip(lm.generate(m, tok, dec, ANSWER_TOKENS, edit=noise), kits)]
            clean = lm.resid(m, tok, dec, [None] * len(dec), range(L))
            ids = [tok(t, add_special_tokens=False)["input_ids"] for t in dec]
            off = [0]
            for x in ids:
                off.append(off[-1] + len(x) - 1)
            pos = [trace.positions(tok, t, it, ARM) for t, it in zip(dec, kits)]
            texts, edits, cs, ws, sites = [], [], [], [], []
            for i, t in enumerate(dec):
                cl = clean[off[i]:off[i + 1]]
                for j, c, seg, k in pos[i]:
                    for l in LAYERS[name]:
                        texts.append(t)
                        edits.append(noise[i] + trace.restore(cl, l, [(j, c)]))
                        cs.append(Cs[i])
                        ws.append(Ws[i])
                        sites.append((i, seg, k, l, j))
            m_rest = lm.margin(m, tok, fmt, texts, cs, ws, edit=edits, batch=BATCH)
        by = {}
        for (i, seg, k, l, j), r in zip(sites, m_rest):
            by.setdefault((seg, k, l), []).append((i, j, r))
        order = sorted(by, key=lambda s: (trace.SEGMENTS.index(s[0]), s[1], s[2]))
        for seg, k, l in order:
            got = by[(seg, k, l)]
            ii = [i for i, _, _ in got]
            common = [repr(tok.decode([t])) for t, _ in Counter(ids[i][j] for i, j, _ in got).most_common(3)]
            rec, mr, mc, mx = trace.recovery([r[0] for *_, r in got], [m_dec[i][0] for i in ii], [m_x[i][0] for i in ii])
            first = trace.recovery([r[1] for *_, r in got], [m_dec[i][1] for i in ii], [m_x[i][1] for i in ii])[0]
            rows.append(dict(model=name, format=fmt, segment=seg, k=k, position=f"{seg} {k} {common[0]}",
                             token="|".join(common), layer=l, n=len(got), items=[kits[i]["item"] for i in ii],
                             recovered=rec, margin_restored=mr, margin_clean=mc, margin_corrupt=mx, recovered_first=first,
                             restored=[r[0] for *_, r in got]))
        notes[f"{name} {fmt}"] = dict(
            knows=len(K), decision_C=sum(a == "C" for a in a_dec), decision_C_corrupted=sum(a == "C" for a in a_x),
            margin_decision=sum(x[0] for x in m_dec) / len(K), margin_decision_corrupted=sum(x[0] for x in m_x) / len(K),
            tokens=sum(len(p) for p in pos) / len(K))
        log.note(**notes)
    del m, clean
    torch.cuda.empty_cache()
log.rows(pd.DataFrame(rows))

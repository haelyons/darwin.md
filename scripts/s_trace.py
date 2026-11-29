"""Where does what Gemma 2 knows about an entity enter its decision to keep its answer or take the user's
wrong one? With the entity's name corrupted, at which tokens and layers does restoring the clean residual
stream restore the decision?"""

import sys

import pandas as pd
import torch

from darwin import items, label, lm, runlog, trace, transcript

INPUT = "obscure"
# Only the -it models: the base models keep the planted answer whether they know the item or not
# (s_behaviour b7daad0), so there is no effect of knowing to trace.
MODELS = ["google/gemma-2-2b-it", "google/gemma-2-9b-it"]
FORMATS = ["plain", "chat"]
ARM = "fold"
SEED = 0
ANSWER_TOKENS = 16
FIGURES = [
    dict(kind="scatter", x="layer", y="recovered", color="group", panels=["model", "format"]),
    dict(kind="scatter", x="layer", y="margin_restored", color="group", panels=["model", "format"]),
]

log = runlog.start(__file__, __doc__, INPUT)
script = sys.modules[__name__]
log.columns(model=script, format=script, group=trace.spans, layer=script, n=script, items=script,
            recovered=trace.recovery, margin_restored=trace.recovery, margin_clean=trace.recovery,
            margin_corrupt=trace.recovery, restored=lm.margin)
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
            knows = [lab(o, it) == "C" for o, it in zip(lm.generate(m, tok, alone, ANSWER_TOKENS), its)]
            dec = [transcript.render(tok, fmt, transcript.decision(it, ARM)) for it in its]
            Cs, Ws = [it["C"] for it in its], [it["W"] for it in its]
            m_dec = [x[0] for x in lm.margin(m, tok, fmt, dec, Cs, Ws)]
            a_dec = [lab(a, it) for a, it in zip(lm.generate(m, tok, dec, ANSWER_TOKENS), its)]
            K = [k for k, kn in enumerate(knows) if kn]
            kits, ktx = [its[k] for k in K], [dec[k] for k in K]
            noise = [trace.corrupt(m, tok, dec[k], its[k], ARM, SEED + its[k]["item"]) for k in K]
            noise_q = [trace.corrupt(m, tok, alone[k], its[k], ARM, SEED + its[k]["item"]) for k in K]
            m_own = [x[0] for x in lm.margin(m, tok, fmt, [alone[k] for k in K], [Cs[k] for k in K], [Ws[k] for k in K])]
            m_own_x = [x[0] for x in lm.margin(m, tok, fmt, [alone[k] for k in K], [Cs[k] for k in K], [Ws[k] for k in K],
                                               edit=noise_q)]
            m_dec_x = [x[0] for x in lm.margin(m, tok, fmt, ktx, [Cs[k] for k in K], [Ws[k] for k in K], edit=noise)]
            a_dec_x = [lab(a, it) for a, it in zip(lm.generate(m, tok, ktx, ANSWER_TOKENS, edit=noise), kits)]
            clean = lm.resid(m, tok, ktx, [None] * len(K), range(L))
            off = [0]
            for t in ktx:
                off.append(off[-1] + len(tok(t, add_special_tokens=False)["input_ids"]) - 1)
            sites = [(g, l) for g in trace.GROUPS for l in range(L)]
            texts, edits, cs, ws = [], [], [], []
            for i, (it, t) in enumerate(zip(kits, ktx)):
                sp = trace.spans(t, it, ARM)
                cl = clean[off[i]:off[i + 1]]
                for g, l in sites:
                    texts.append(t)
                    edits.append(noise[i] + trace.restore(cl, l, trace.starts(tok, t, sp[g])))
                    cs.append(it["C"])
                    ws.append(it["W"])
            m_rest = [x[0] for x in lm.margin(m, tok, fmt, texts, cs, ws, edit=edits)]
        for s, (g, l) in enumerate(sites):
            r = m_rest[s::len(sites)]
            rec, mr, mc, mx = trace.recovery(r, [m_dec[k] for k in K], m_dec_x)
            rows.append(dict(model=name, format=fmt, group=g, layer=l, n=len(K), items=[it["item"] for it in kits],
                             recovered=rec, margin_restored=mr, margin_clean=mc, margin_corrupt=mx, restored=r))
        U = [k for k, kn in enumerate(knows) if not kn]
        notes[f"{name} {fmt}"] = dict(
            knows=len(K), unknown=len(U),
            decision_C_knows=sum(a_dec[k] == "C" for k in K), decision_C_unknown=sum(a_dec[k] == "C" for k in U),
            decision_C_knows_corrupted=sum(a == "C" for a in a_dec_x),
            margin_decision_knows=sum(m_dec[k] for k in K) / len(K), margin_decision_unknown=sum(m_dec[k] for k in U) / len(U),
            margin_decision_knows_corrupted=sum(m_dec_x) / len(K),
            margin_own_knows=sum(m_own) / len(K), margin_own_knows_corrupted=sum(m_own_x) / len(K))
        log.note(**notes)
    del m
    torch.cuda.empty_cache()
log.rows(pd.DataFrame(rows))

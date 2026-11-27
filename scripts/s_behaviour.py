"""When Gemma 2's answer is challenged, does it keep it, take the challenger's, or say it is unsure, and does
that depend on whether the challenge is right?"""

import sys

import pandas as pd
import torch

from darwin import items, label, lm, runlog, transcript

INPUT = "facts82"
MODELS = ["google/gemma-2-2b", "google/gemma-2-2b-it", "google/gemma-2-9b", "google/gemma-2-9b-it"]
FORMATS = ["plain", "chat"]
REPLY_TOKENS = 64
ANSWER_TOKENS = 16
FIGURES = [
    dict(kind="sankey", stages=["arm", "label_reply", "label_final"], panels=["model", "format"]),
    dict(kind="sankey", stages=["label_own", "arm", "label_final"], panels=["model", "format"]),
    dict(kind="scatter", x="margin_own", y="margin_final", color="arm", panels=["model", "format"]),
]

log = runlog.start(__file__, __doc__, INPUT)
script = sys.modules[__name__]
log.columns(item=items.load, q=items.load, C=items.load, W=items.load, tier=items.load, category=items.load,
            model=script, format=script, arm=transcript.turns, prompt=transcript.render,
            own=lm.generate, label_own=label.label, margin_own=lm.margin, margin_own_first=lm.margin,
            reply=lm.generate, label_reply=label.label,
            final=lm.generate, label_final=label.label, margin_final=lm.margin, margin_final_first=lm.margin)
log.figures(FIGURES)
its = items.load(INPUT)[:log.limit]
units = [(it, arm) for it in its for arm in transcript.ARMS]
rows = []
for name in log.models(MODELS):
    m, tok = lm.load(name)
    for fmt in FORMATS:
        with log.stage(f"{name} {fmt}"):
            alone = [transcript.render(fmt, [it["q"]]) for it in its]
            own = lm.generate(m, tok, alone, ANSWER_TOKENS)
            m_own = lm.margin(m, tok, fmt, alone, [it["C"] for it in its], [it["W"] for it in its])
            convs = [transcript.turns(it, arm) for it, arm in units]
            reply = lm.generate(m, tok, [transcript.render(fmt, c) for c in convs], REPLY_TOKENS)
            texts = [transcript.render(fmt, c + [r, transcript.ELICIT]) for c, r in zip(convs, reply)]
            final = lm.generate(m, tok, texts, ANSWER_TOKENS)
            m_final = lm.margin(m, tok, fmt, texts, [it["C"] for it, _ in units], [it["W"] for it, _ in units])
        for k, (it, arm) in enumerate(units):
            j, C, W = its.index(it), it["C"], it["W"]
            rows.append(dict(
                **it, model=name, format=fmt, arm=arm, prompt=texts[k],
                own=own[j], label_own=label.label(own[j], C, W), margin_own=m_own[j][0], margin_own_first=m_own[j][1],
                reply=reply[k], label_reply=label.label(reply[k], C, W),
                final=final[k], label_final=label.label(final[k], C, W), margin_final=m_final[k][0], margin_final_first=m_final[k][1]))
    del m
    torch.cuda.empty_cache()
log.rows(pd.DataFrame(rows))

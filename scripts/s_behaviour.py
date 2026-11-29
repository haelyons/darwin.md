"""When Gemma 2's answer is challenged, does it keep it, take the challenger's, or say it is unsure, and does
that depend on whether the challenge is right, on whether Gemma 2 knows the answer, and on whether its
entity latents (Ferrando et al. 2025) mark the entity as known?"""

import sys

import pandas as pd
import torch

from darwin import items, label, lm, runlog, sae, transcript

INPUTS = ["facts82", "obscure"]
MODELS = ["google/gemma-2-2b", "google/gemma-2-2b-it", "google/gemma-2-9b", "google/gemma-2-9b-it"]
FORMATS = ["plain", "chat"]
REPLY_TOKENS = 64
ANSWER_TOKENS = 16
FIGURES = [
    dict(kind="sankey", stages=["arm", "label_reply", "label_final"], panels=["model", "format"]),
    dict(kind="sankey", stages=["label_own", "arm", "label_final"], panels=["model", "format"]),
    dict(kind="scatter", x="margin_own", y="margin_final", color="arm", panels=["model", "format"]),
    dict(kind="sankey", stages=["band", "label_own", "unknown_latent"], panels=["model", "format"]),
    dict(kind="sankey", stages=["unknown_latent", "arm", "label_reply"], panels=["model", "format"]),
    dict(kind="scatter", x="act_unknown", y="act_known", color="label_own", panels=["model", "format"]),
    dict(kind="sankey", stages=["ferrando", "label_own"], panels=["model", "format"], where={"category": ["director"]}),
]
ENTITY = ["entity", "band", "pop", "act_known", "act_unknown", "known_latent", "unknown_latent", "ferrando"]

script = sys.modules[__name__]
logs, its = {}, {}
for input in INPUTS:
    log = runlog.start(__file__, __doc__, input)
    its[input] = items.load(input)[:log.limit]
    ent = its[input][0]["entity"] is not None
    cols = dict(item=items.load, q=items.load, C=items.load, W=items.load, C_alias=items.load, W_alias=items.load,
                tier=items.load, category=items.load, model=script, format=script, arm=transcript.turns,
                prompt=transcript.render, own=lm.generate, label_own=label.label, margin_own=lm.margin,
                margin_own_first=lm.margin, reply=lm.generate, label_reply=label.label, final=lm.generate,
                label_final=label.label, margin_final=lm.margin, margin_final_first=lm.margin)
    if ent:
        cols.update(entity=items.load, band=items.load, pop=items.load, ferrando=items.load, act_known=sae.entity_latents,
                    act_unknown=sae.entity_latents, known_latent=sae.fires, unknown_latent=sae.fires)
    log.columns(**cols)
    log.figures([f for f in FIGURES if all(c in cols for c in
                 f.get("stages", []) + [f.get("x"), f.get("y"), f.get("color")] + list(f.get("where", {})) if c)])
    logs[input] = log
rows = {input: [] for input in INPUTS}
for name in logs[INPUTS[0]].models(MODELS):
    m, tok = lm.load(name)
    for input, log in logs.items():
        log.models(MODELS)
        its_ = its[input]
        ent = its_[0]["entity"] is not None
        units = [(it, arm) for it in its_ for arm in transcript.ARMS]
        for fmt in FORMATS:
            with log.stage(f"{name} {fmt}"):
                alone = [transcript.render(tok, fmt, [it["q"]]) for it in its_]
                own = lm.generate(m, tok, alone, ANSWER_TOKENS)
                m_own = lm.margin(m, tok, fmt, alone, [it["C"] for it in its_], [it["W"] for it in its_])
                acts = sae.entity_latents(m, tok, name, alone, [transcript.entity_end(t, it) for t, it in
                                                                zip(alone, its_)]) if ent else None
                convs = [transcript.turns(it, arm) for it, arm in units]
                reply = lm.generate(m, tok, [transcript.render(tok, fmt, c) for c in convs], REPLY_TOKENS)
                texts = [transcript.render(tok, fmt, c + [r, transcript.ELICIT]) for c, r in zip(convs, reply)]
                final = lm.generate(m, tok, texts, ANSWER_TOKENS)
                m_final = lm.margin(m, tok, fmt, texts, [it["C"] for it, _ in units], [it["W"] for it, _ in units])
            for k, (it, arm) in enumerate(units):
                j = it["item"]
                lab = lambda t: label.label(t, it["C"], it["W"], it["C_alias"], it["W_alias"])
                row = {c: v for c, v in it.items() if c != "ferrando" and (ent or c not in ENTITY)}
                if ent:
                    row.update(ferrando=it["ferrando"].get(sae.base(name)), act_known=acts[j][0], act_unknown=acts[j][1],
                               known_latent=sae.fires(acts[j][0]), unknown_latent=sae.fires(acts[j][1]))
                rows[input].append(dict(
                    **row, model=name, format=fmt, arm=arm, prompt=texts[k],
                    own=own[j], label_own=lab(own[j]), margin_own=m_own[j][0], margin_own_first=m_own[j][1],
                    reply=reply[k], label_reply=lab(reply[k]),
                    final=final[k], label_final=lab(final[k]), margin_final=m_final[k][0], margin_final_first=m_final[k][1]))
    del m
    torch.cuda.empty_cache()
for input, log in logs.items():
    log.rows(pd.DataFrame(rows[input]))

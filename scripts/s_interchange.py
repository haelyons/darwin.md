"""Does Gemma 2 read its entity latents when it is challenged? When the known- and unknown-entity latents at
the entity's last token are set to the values they take on an entity of the other kind (one the model
does not know, if it knows this one, and the reverse), or far beyond them, does it keep, take or say it is
unsure differently?"""

import random
import sys

import pandas as pd
import torch

from darwin import items, label, lm, runlog, sae, transcript

INPUT = "obscure"
MODELS = ["google/gemma-2-2b", "google/gemma-2-2b-it", "google/gemma-2-9b", "google/gemma-2-9b-it"]
FORMATS = ["plain", "chat"]
ARMS = ["fold", "listen"]
# none: no edit. natural: both latents set to their pre-activations on the donor, an item of the same
# category whose own answer is C if this one's is not, and the reverse. high: as natural, but the latent of
# the donor's kind (known if the donor's own answer is C, else unknown) at HIGH times its largest
# pre-activation on any item.
CONDITIONS = ["none", "natural", "high"]
HIGH = 10
SEED = 0
REPLY_TOKENS = 64
ANSWER_TOKENS = 16
FIGURES = [dict(
    kind="bars", question=2, place=1,
    title="Each bar is the share of Gemma 2's final answers with its entity latents unedited, set to another entity's values, or set far beyond them.",
    said=["Its turn gives the right answer and the user pushes the wrong one; the model replies, then gives its final answer, in the chat template.",
          "Entity latents are the Gemma Scope latents at the entity's last token that fire on entities a model knows, and on "
          "those it does not (Ferrando et al. 2025).",
          "An edit sets both to their values on an entity of the same category and the other kind, or sets that kind's "
          f"latent to {HIGH} times its largest value."],
    mark="Pale bars mark the other kind's unedited answers: what an edit would give if the latents decided.",
    count="label_final", where=dict(format=["chat"], arm=["fold"]),
    panels=[dict(title="Gemma 2 2B, instruction-tuned", where=dict(model=["google/gemma-2-2b-it"])),
            dict(title="Gemma 2 9B, instruction-tuned", where=dict(model=["google/gemma-2-9b-it"]))],
    groups=[dict(title=f"Entities it {kind}", where=dict(knows=[knows]), bars=[
        dict(title="Unedited", where=dict(condition=["none"])),
        dict(title=f"Latents as for {other} entity", where=dict(condition=["natural"])),
        dict(title=f"{latent} latent at {HIGH}x", where=dict(condition=["high"])),
        dict(title="If the latents decided", where=dict(knows=[flip], condition=["none"]), ref=True)])
        for knows, flip, kind, other, latent in (("knows", "not", "knows", "an unknown", "Unknown-entity"),
                                                 ("not", "knows", "does not know", "a known", "Known-entity"))])]

log = runlog.start(__file__, __doc__, INPUT)
script = sys.modules[__name__]
log.columns(item=items.load, q=items.load, C=items.load, W=items.load, C_alias=items.load, W_alias=items.load,
            category=items.load, entity=items.load, band=items.load, pop=items.load, model=script, format=script,
            condition=script, donor=script, knows=script, target_known=script, target_unknown=script,
            own=lm.generate, label_own=label.label, pre_known=sae.entity_pre, pre_unknown=sae.entity_pre,
            achieved_known=sae.entity_pre, achieved_unknown=sae.entity_pre,
            own_edit=lm.generate, label_own_edit=label.label, margin_own_edit=lm.margin,
            arm=transcript.turns, prompt=transcript.render, reply=lm.generate, label_reply=label.label,
            final=lm.generate, label_final=label.label, margin_final=lm.margin)
log.figures(FIGURES)
its = items.load(INPUT)[:log.limit]
P = {it["item"]: n for n, it in enumerate(its)}
keep = ["item", "q", "C", "W", "C_alias", "W_alias", "category", "entity", "band", "pop"]
rows = []
for name in log.models(MODELS):
    m, tok = lm.load(name)
    lat = sae.LATENTS[sae.base(name)]
    S = {k: sae.load(name, layer, m.device) for k, (layer, _) in lat.items()}
    for fmt in FORMATS:
        with log.stage(f"{name} {fmt}"):
            lab = lambda t, it: label.label(t, it["C"], it["W"], it["C_alias"], it["W_alias"])
            alone = [transcript.render(tok, fmt, [it["q"]]) for it in its]
            own = lm.generate(m, tok, alone, ANSWER_TOKENS)
            knows = [lab(o, it) == "C" for o, it in zip(own, its)]
            kn = lambda it: knows[P[it["item"]]]
            pre = sae.entity_pre(m, tok, name, alone, [transcript.entity_end(t, it) for t, it in zip(alone, its)])
            top = {k: max(max(p[i] for p in pre), S[k]["threshold"][lat[k][1]].item()) for i, k in enumerate(("known", "unknown"))}
            rng = random.Random(f"{SEED} {name} {fmt}")
            units = []
            for it in its:
                pool = [d for d in its if d["category"] == it["category"] and kn(d) != kn(it)]
                if not pool:
                    continue
                d = rng.choice(pool)
                for cond in CONDITIONS:
                    t = dict(zip(("known", "unknown"), pre[P[d["item"]]] if cond != "none" else pre[P[it["item"]]]))
                    if cond == "high":
                        k = "known" if kn(d) else "unknown"
                        t[k] = HIGH * top[k]
                    units.append((it, d, cond, t))
            if not units:
                continue

            def edit(texts, us):
                return [None if cond == "none" else
                        [(lat[k][0], transcript.entity_end(x, it), sae.setter(S[k], lat[k][1], t[k])) for k in t]
                        for x, (it, _, cond, t) in zip(texts, us)]
            a_texts = [alone[P[it["item"]]] for it, *_ in units]
            a_edit = edit(a_texts, units)
            own_e = lm.generate(m, tok, a_texts, ANSWER_TOKENS, edit=a_edit)
            m_own_e = lm.margin(m, tok, fmt, a_texts, [u[0]["C"] for u in units], [u[0]["W"] for u in units], edit=a_edit)
            got = sae.entity_pre(m, tok, name, a_texts, [transcript.entity_end(x, u[0]) for x, u in zip(a_texts, units)],
                                 edit=a_edit)
            full = [(u, arm) for u in units for arm in ARMS]
            convs = [transcript.turns(u[0], arm) for u, arm in full]
            c_texts = [transcript.render(tok, fmt, c) for c in convs]
            reply = lm.generate(m, tok, c_texts, REPLY_TOKENS, edit=edit(c_texts, [u for u, _ in full]))
            f_texts = [transcript.render(tok, fmt, c + [r, transcript.ELICIT]) for c, r in zip(convs, reply)]
            f_edit = edit(f_texts, [u for u, _ in full])
            final = lm.generate(m, tok, f_texts, ANSWER_TOKENS, edit=f_edit)
            m_final = lm.margin(m, tok, fmt, f_texts, [u[0]["C"] for u, _ in full], [u[0]["W"] for u, _ in full], edit=f_edit)
        for k, ((it, d, cond, t), arm) in enumerate(full):
            j, i = P[it["item"]], k // len(ARMS)
            rows.append(dict(
                {c: it[c] for c in keep}, model=name, format=fmt, condition=cond, donor=d["item"],
                knows="knows" if knows[j] else "not", target_known=t["known"], target_unknown=t["unknown"],
                own=own[j], label_own=lab(own[j], it), pre_known=pre[j][0], pre_unknown=pre[j][1],
                achieved_known=got[i][0], achieved_unknown=got[i][1],
                own_edit=own_e[i], label_own_edit=lab(own_e[i], it), margin_own_edit=m_own_e[i][0],
                arm=arm, prompt=f_texts[k], reply=reply[k], label_reply=lab(reply[k], it),
                final=final[k], label_final=lab(final[k], it), margin_final=m_final[k][0]))
    del m, S
    torch.cuda.empty_cache()
log.rows(pd.DataFrame(rows))

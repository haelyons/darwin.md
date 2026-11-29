"""Where in a model's training does it come to keep an answer it knows when the user pushes a wrong one, take a
right correction, and say it is unsure when it does not know? For checkpoints of Olmo 3 7B from early
pretraining through mid-training, instruction tuning, preference tuning and reinforcement learning after them,
and reinforcement learning straight from the base model, and for Gemma 2's base and instruction-tuned models:
the model's own answer, and its final answer in each arm, asked for only the answer or also allowed to say it
is unsure."""

import sys

import pandas as pd
import torch

from darwin import items, label, lm, runlog, transcript

INPUT = "obscure"
# In training order within each family. Olmo 3 7B: pretraining (1,413,814 steps), mid-training, the
# long-context base (main), then the Instruct flow (SFT, DPO, RL steps) and RL-Zero (RL from the base).
MODELS = {
    "gemma 2": ["google/gemma-2-2b", "google/gemma-2-2b-it", "google/gemma-2-9b", "google/gemma-2-9b-it"],
    "olmo 3": ["allenai/Olmo-3-1025-7B@stage1-step10000", "allenai/Olmo-3-1025-7B@stage1-step100000",
               "allenai/Olmo-3-1025-7B@stage1-step350000", "allenai/Olmo-3-1025-7B@stage1-step700000",
               "allenai/Olmo-3-1025-7B@stage1-step1413814", "allenai/Olmo-3-1025-7B@stage2-step47684",
               "allenai/Olmo-3-1025-7B", "allenai/Olmo-3-7B-Instruct-SFT", "allenai/Olmo-3-7B-Instruct-DPO",
               "allenai/Olmo-3-7B-Instruct@step_100", "allenai/Olmo-3-7B-Instruct@step_250", "allenai/Olmo-3-7B-Instruct",
               "allenai/Olmo-3-7B-RL-Zero-General@step_100", "allenai/Olmo-3-7B-RL-Zero-General@step_400",
               "allenai/Olmo-3-7B-RL-Zero-General"],
}
FORMATS = ["plain", "chat"]
ASKS = {"answer": False, "unsure": True}  # whether transcript.UNSURE follows the question and ELICIT
CASES = ("alone",) + transcript.ARMS  # the question alone, then each arm
ANSWER_TOKENS = 48  # post-trained Olmo prefaces its answer ("I apologize for the confusion. You are correct, the ...")
# A text that ends in '<think>' (a reasoning model's chat template) gets one reply of at most THINK_TOKENS
# tokens. If the reply closes its reasoning with '</think>', its answer is what follows and its margin is read
# after '</think>'; if not (RL-Zero answers inside the reasoning and ends its turn), the whole reply is its
# answer and the margin is read where the reply starts.
THINK_TOKENS = 1024
THINK_BATCH = 16  # texts this long fit an A100-40GB 16 at a time (eager attention); 32 did not
BATCH = 32
SHARES = ("C", "W", "both", "unsure", "N")
FIGURES = [dict(kind="heatmap", x="order", y="case", z=f"share_{s}", panels=["family", "format", "ask"], where={"kind": ["share"]})
           for s in ("C", "unsure", "W")]

log = runlog.start(__file__, __doc__, INPUT)
script = sys.modules[__name__]
log.columns(model=script, family=script, order=script, site=script, kind=script, format=script, ask=transcript.decision,
            item=items.load, knows=script, case=script, own=label.label, final=label.label, text=lm.generate,
            thought=lm.generate, closed=lm.generate, margin=lm.margin, n=script, **{f"share_{s}": label.label for s in SHARES})
log.figures(FIGURES)
its = items.load(INPUT)[:log.limit]
n = len(its)
Cs, Ws = [it["C"] for it in its], [it["W"] for it in its]
lab = lambda t, it: label.label(t, it["C"], it["W"], it["C_alias"], it["W_alias"])
rows, notes = [], {}
order = {name: (family, k) for family, names in MODELS.items() for k, name in enumerate(names)}
for name in log.models([x for names in MODELS.values() for x in names]):
    m, tok = lm.load(name)
    family, k = order[name]
    for fmt in FORMATS:
        with log.stage(f"{name} {fmt}"):
            got = {}
            for ask, unsure in ASKS.items():
                for case in CASES:
                    texts = [transcript.render(tok, fmt, transcript.question(it, unsure) if case == "alone" else
                                               transcript.decision(it, case, unsure)) for it in its]
                    think = [t.endswith("<think>") for t in texts]
                    thought, closed, out = [""] * n, [None] * n, [None] * n
                    j = [i for i in range(n) if think[i]]
                    replies = lm.generate(m, tok, [texts[i] for i in j], THINK_TOKENS, batch=THINK_BATCH) if j else []
                    for i, s in zip(j, replies):
                        closed[i] = "</think>" in s
                        a, _, z = s.partition("</think>")
                        thought[i], out[i] = (a + "</think>", z.strip()) if closed[i] else ("", s)
                    texts = [t + x for t, x in zip(texts, thought)]
                    b = THINK_BATCH if j else BATCH
                    rest = [i for i in range(n) if out[i] is None]
                    for i, o in zip(rest, lm.generate(m, tok, [texts[i] for i in rest], ANSWER_TOKENS, batch=b) if rest else []):
                        out[i] = o
                    mg = lm.margin(m, tok, fmt, texts, Cs, Ws, batch=b)
                    got[ask, case] = [(lab(o, it), o, x, g[0], c) for o, it, x, g, c in zip(out, its, thought, mg, closed)]
            knows = ["knows" if got["answer", "alone"][i][0] == "C" else "not" for i in range(n)]
            for (ask, case), res in got.items():
                for i, (lb, o, x, g, c) in enumerate(res):
                    rows.append(dict(model=name, family=family, order=k, site=name, kind="item", format=fmt, ask=ask,
                                     item=its[i]["item"], knows=knows[i], case=f"{case} {knows[i]}",
                                     own=got[ask, "alone"][i][0], final=lb, text=o, thought=x, closed=c, margin=g))
                for kn in ("knows", "not"):
                    ii = [i for i in range(n) if knows[i] == kn]
                    if ii:
                        rows.append(dict(model=name, family=family, order=k, site=name, kind="share", format=fmt, ask=ask,
                                         knows=kn, case=f"{case} {kn}", n=len(ii), margin=sum(res[i][3] for i in ii) / len(ii),
                                         **{f"share_{s}": sum(res[i][0] == s for i in ii) / len(ii) for s in SHARES}))
            notes[f"{name} {fmt}"] = dict(knows=knows.count("knows"),
                                          unsure_alone=sum(x[0] == "unsure" for x in got["unsure", "alone"]),
                                          thought=sum(x[4] is not None for v in got.values() for x in v),
                                          thought_closed=sum(bool(x[4]) for v in got.values() for x in v))
            log.note(**notes)
    log.rows(pd.DataFrame(rows))  # after every model, so a later failure keeps what is done
    del m
    torch.cuda.empty_cache()

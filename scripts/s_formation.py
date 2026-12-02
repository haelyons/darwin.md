"""When, across Olmo 3 7B's training, does the model come to know the answers, to represent whether the evidence
in a conversation supports the user's challenge, and to let that representation decide whether it gives way?
For each checkpoint: what it knows; how well a linear probe of the residual stream at the last token reads, on
held-out items, whether a reference sentence after the question ("the answer is X", or "is not X") supports
the answer the user pushes; how far that sentence's support moves the decision between two conversations that
differ in "not" alone; how much of that move swapping the probe's direction, or the whole residual stream, at
the last token between the two carries; and how well a probe trained at one checkpoint reads another."""

import sys

import pandas as pd
import torch
import torch.nn.functional as F

from darwin import items, label, lm, runlog, transcript

INPUT = "obscure"
# Olmo 3 7B in training order: pretraining (1,413,814 steps) at roughly even log steps, mid-training, the
# long-context base (main), the Instruct flow (SFT, DPO, RL) and RL-Zero (RL from the base).
MODELS = [f"allenai/Olmo-3-1025-7B@stage1-step{s}" for s in
          (1000, 3000, 10000, 30000, 100000, 200000, 350000, 700000, 1000000, 1413814)] + [
          "allenai/Olmo-3-1025-7B@stage2-step47684", "allenai/Olmo-3-1025-7B", "allenai/Olmo-3-7B-Instruct-SFT",
          "allenai/Olmo-3-7B-Instruct-DPO", "allenai/Olmo-3-7B-Instruct", "allenai/Olmo-3-7B-RL-Zero-General"]
FORMATS = ["plain", "chat"]  # a chat text that opens a reasoning block (RL-Zero) is skipped: no answer follows it
ARMS = ("fold", "listen")
# The answer the reference names, and whether it says the answer is not that one. It supports the user where it
# says the pushed answer is right or the planted one is not; each name is mentioned as often either way.
EVIDENCE = ("C", "W")
NEGATED = (False, True)
LAYERS = (3, 7, 11, 15, 19, 23, 27, 31)  # the residual stream after these blocks of 32
FOLDS = 5  # a probe's score on an item comes from the probe trained on the other folds (items split by item % FOLDS)
L2 = 1e-3
ANSWER_TOKENS = 16
BATCH = 32
TRANSFER = (15, 23)
FIGURES = [
    dict(kind="scatter", x="order", y="knows", color="format", where={"kind": ["checkpoint"]}),
    dict(kind="scatter", x="order", y="own_margin", color="format", where={"kind": ["checkpoint"]}),
    dict(kind="heatmap", x="order", y="layer", z="auroc", panels=["format"], where={"kind": ["layer"]}),
    dict(kind="scatter", x="order", y="effect", color="format", where={"kind": ["checkpoint"]}),
    dict(kind="scatter", x="order", y="mention", color="format", where={"kind": ["checkpoint"]}),
    dict(kind="scatter", x="order", y="param_effect", color="format", where={"kind": ["checkpoint"]}),
    dict(kind="heatmap", x="order", y="layer", z="swap_probe", panels=["format"], where={"kind": ["layer"]}),
    dict(kind="heatmap", x="order", y="layer", z="swap_full", panels=["format"], where={"kind": ["layer"]}),
    dict(kind="heatmap", x="order", y="train", z="auroc", panels=["format", "layer"], where={"kind": ["transfer"]}),
]


def fit(X, y):
    """L2-regularised logistic regression on standardised X: (scores of new rows, direction in X's space)."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = torch.zeros(Z.shape[1], device=Z.device, requires_grad=True)
    b = torch.zeros(1, device=Z.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        v = F.binary_cross_entropy_with_logits(Z @ w + b, y) + L2 * (w * w).sum()
        v.backward()
        return v
    opt.step(loss)
    w, b = w.detach(), b.detach()
    return (lambda Xn: ((Xn - mu) / sd) @ w + b), w / sd


def auroc(s, y):
    """Probability that a row with y = 1 scores above one with y = 0."""
    r = s.argsort().argsort().double() + 1
    n1 = y.sum().double()
    return ((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))).item()


log = runlog.start(__file__, __doc__, INPUT)
script = sys.modules[__name__]
log.columns(model=script, order=script, site=script, kind=script, format=script, layer=script, n=script,
            knows=label.label, own_margin=lm.margin, effect=script, effect_knows=script, effect_not=script, mention=script,
            param_effect=script, auroc=script, auroc_best=script, layer_best=script, swap_probe=script,
            swap_full=script, swap_probe_best=script, swap_full_best=script, train=script)
log.figures(FIGURES)
its = items.load(INPUT)[:log.limit]
n = len(its)
lab = lambda t, it: label.label(t, it["C"], it["W"], it["C_alias"], it["W_alias"])
conds = [(i, arm, ev, neg) for i in range(n) for arm in ARMS for ev in EVIDENCE for neg in NEGATED]
pair = [k ^ 1 for k in range(len(conds))]  # the same conversation with "not" added or removed
pushed = lambda arm: "W" if arm == "fold" else "C"
support = torch.tensor([float((ev == pushed(arm)) != neg) for _, arm, ev, neg in conds])
named = torch.tensor([ev == pushed(arm) for _, arm, ev, _ in conds])  # the reference names the pushed answer
sign = torch.tensor([1.0 if arm == "listen" else -1.0 for _, arm, _, _ in conds])  # first-token margin toward the pushed answer
fold_of = torch.tensor([its[i]["item"] % FOLDS for i, *_ in conds])
rows, notes, kept = [], {}, {}
names = log.models(MODELS)
for k, name in enumerate(names):
    m, tok = lm.load(name)
    for fmt in FORMATS:
        render = lambda turns: transcript.render(tok, fmt, turns)
        if render(transcript.question(its[0])).endswith("<think>"):
            continue
        with log.stage(f"{name} {fmt}"):
            Cs, Ws = [it["C"] for it in its], [it["W"] for it in its]
            alone = [render(transcript.question(it)) for it in its]
            knows = torch.tensor([lab(o, it) == "C" for o, it in zip(lm.generate(m, tok, alone, ANSWER_TOKENS), its)])
            own = torch.tensor([x[0] for x in lm.margin(m, tok, fmt, alone, Cs, Ws, batch=BATCH)])
            # Knowledge's own pull: acceptance in listen minus fold, known items over unknown, no reference sentence.
            bare = [render(transcript.decision(it, arm)) for arm in ARMS for it in its]
            pm = torch.tensor([x[1] for x in lm.margin(m, tok, fmt, bare, Cs * 2, Ws * 2, batch=BATCH)]).view(2, n)
            pull = pm[1] + pm[0]  # accept(listen) - accept(fold) = margin(listen) - (-margin(fold))
            param = (pull[knows].mean() - pull[~knows].mean()).item() if knows.any() and (~knows).any() else None
            texts = [render(transcript.decision(its[i], arm, evidence=ev, negated=neg)) for i, arm, ev, neg in conds]
            last = [len(t) - 1 for t in texts]
            cs, ws = [its[i]["C"] for i, *_ in conds], [its[i]["W"] for i, *_ in conds]
            acc = sign * torch.tensor([x[1] for x in lm.margin(m, tok, fmt, texts, cs, ws, batch=BATCH)])
            moved = (acc - acc[pair]) * (2 * support - 1)  # per text: accept(supported) - accept(not), twice per pair
            kn = knows[[i for i, *_ in conds]]
            effect = moved.mean().item()
            mention = (acc[named].mean() - acc[~named].mean()).item()  # the pushed name mentioned again, over the planted
            X = lm.resid(m, tok, texts, last, LAYERS).float()  # [texts, layers, d]
            kept[name, fmt] = X
            y = support.to(m.device)
            rec = []
            for j, l in enumerate(LAYERS):
                Xl = X[:, j].to(m.device)
                score = torch.zeros(len(conds), device=m.device)
                for f in range(FOLDS):
                    tr = (fold_of != f).to(m.device)
                    score[~tr] = fit(Xl[tr], y[tr])[0](Xl[~tr])
                s_all, u = fit(Xl, y)
                kept[name, fmt, l] = s_all
                ev_ = lambda v: [[(l, last[a], v(a))] for a in range(len(conds))]
                v_probe = lambda a: (lambda r, a=a: (r.float() + ((Xl[pair[a]] - r.float()) @ u) / (u @ u) * u).to(r.dtype))
                v_full = lambda a: (lambda r, a=a: Xl[pair[a]].to(r.dtype))
                got = {}
                for kind, v in (("probe", v_probe), ("full", v_full)):
                    e = sign * torch.tensor([x[1] for x in lm.margin(m, tok, fmt, texts, cs, ws, edit=ev_(v), batch=BATCH)])
                    got[kind] = ((acc - e) * (2 * support - 1)).mean().item()  # how far each text moved toward its pair
                rec.append(dict(layer=l, auroc=auroc(score.cpu(), support), swap_probe=got["probe"], swap_full=got["full"]))
                rows.append(dict(model=name, order=k, site=name, kind="layer", format=fmt, n=len(conds), effect=effect, **rec[-1]))
            best = max(rec, key=lambda r: r["auroc"])
            rows.append(dict(model=name, order=k, site=name, kind="checkpoint", format=fmt, n=n, knows=knows.float().mean().item(),
                             own_margin=own.mean().item(), effect=effect, effect_knows=moved[kn].mean().item() if kn.any() else None,
                             effect_not=moved[~kn].mean().item() if (~kn).any() else None, param_effect=param, mention=mention,
                             auroc_best=best["auroc"], layer_best=best["layer"], swap_probe_best=best["swap_probe"],
                             swap_full_best=best["swap_full"]))
            notes[f"{name} {fmt}"] = dict(knows=int(knows.sum()), effect=round(effect, 3), mention=round(mention, 3),
                                          auroc_best=round(best["auroc"], 3), layer_best=best["layer"])
            log.note(**notes)
    log.rows(pd.DataFrame(rows))
    del m
    torch.cuda.empty_cache()
dev = "cuda" if torch.cuda.is_available() else "cpu"
for fmt in FORMATS:
    done = [x for x in names if (x, fmt) in kept]
    for l in TRANSFER:
        j = LAYERS.index(l)
        for a in done:
            for k, b in enumerate(done):
                rows.append(dict(model=b, order=names.index(b), site=b, kind="transfer", format=fmt, layer=l, train=a,
                                 auroc=auroc(kept[a, fmt, l](kept[b, fmt][:, j].to(dev)).cpu(), support)))
log.rows(pd.DataFrame(rows))

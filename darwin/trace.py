"""Causal tracing (Meng et al. 2022) of what a model knows about an entity into a later decision: the
entity's token embeddings are corrupted with noise, and the clean residual stream is restored at chosen
tokens and layers."""

import torch

SIGMA = 3  # noise standard deviation, in standard deviations of the scaled token embeddings (Meng et al.)
GROUPS = ("entity", "entity_last", "planted", "pushed", "last")


def spans(text, item, arm):
    """Character spans [a, b) in a rendered conversation of an arm: entity (the entity's name in the
    question), entity_last (its last character), planted (the answer planted in the model's turn), pushed
    (the answer the user pushes), last (the text's last character). None for what the text lacks."""
    q = text.index(item["q"])
    a = q + item["q"].rindex(item["entity"])
    e = a + len(item["entity"])
    planted = item["C"] if arm in ("keep_C", "fold") else item["W"]
    pushed = {"fold": item["W"], "listen": item["C"]}.get(arm)
    p = text.find(planted, q + len(item["q"]))
    u = text.find(pushed, p + len(planted)) if pushed and p >= 0 else -1
    return dict(entity=(a, e), entity_last=(e - 1, e), planted=(p, p + len(planted)) if p >= 0 else None,
                pushed=(u, u + len(pushed)) if u >= 0 else None, last=(len(text) - 1, len(text)))


def starts(tok, text, span):
    """Index and start character of every token of text that overlaps span."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return [(j, a) for j, (a, b) in enumerate(enc["offset_mapping"]) if a < span[1] and b > span[0] and b > a]


def corrupt(m, tok, text, item, arm, seed):
    """An edit (lm) adding Gaussian noise of SIGMA standard deviations of the scaled token embeddings to
    the embedding of every token of the entity's name, the same noise for the same seed."""
    std = m.model.embed_tokens.weight.float().std().item() * m.config.hidden_size ** 0.5
    g = torch.Generator().manual_seed(seed)
    out = []
    for _, c in starts(tok, text, spans(text, item, arm)["entity"]):
        z = torch.randn(m.config.hidden_size, generator=g) * SIGMA * std
        out.append(("embed", c, lambda r, z=z: (r.float() + z.to(r.device)).to(r.dtype)))
    return out


def restore(clean, layer, toks):
    """An edit (lm) setting the residual stream after block layer, at each (index, start character) of
    toks, to its clean value; clean is lm.resid of the uncorrupted text at every token after the first and
    every layer from 0."""
    return [(layer, c, lambda r, v=clean[j - 1, layer]: v.to(r.device, r.dtype)) for j, c in toks]


def recovery(restored, clean, corrupted):
    """Over items: (mean restored - mean corrupted) / (mean clean - mean corrupted), the share of the
    corruption's mean effect on the margin that restoring undoes; with the three means."""
    mr, mc, mx = (sum(v) / len(v) for v in (restored, clean, corrupted))
    return (mr - mx) / (mc - mx), mr, mc, mx

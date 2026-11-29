"""Causal tracing (Meng et al. 2022) of what a model knows about an entity into a later decision: the
entity's token embeddings are corrupted with noise, and the clean residual stream is restored at chosen
tokens and layers, or the clean outputs of chosen attention heads at one token."""

import torch

SIGMA = 3  # noise standard deviation, in standard deviations of the scaled token embeddings (Meng et al.)
GROUPS = ("entity", "entity_last", "planted", "pushed", "last")
SEGMENTS = ("before", "entity", "question", "turn", "planted", "challenge", "pushed", "after")
# Gupta 2026 ("Many Biases, One Circuit", arXiv 2610.22937), (layer, head) from 0. 2b: Table 2's readers and
# writer hub, the set patched in its two-turn retraction test (App. G.3, 0.75 of retractions reversed), and
# App. C.1's readers and writers. 9b: Table 2's readers and its monitor head; its writers are "distributed".
GUPTA = {
    "google/gemma-2-2b-it": {"gupta retraction": [(18, 6), (14, 2), (13, 6), (17, 3)],
                             "gupta readers": [(13, 6), (13, 2), (14, 2)], "gupta writers": [(15, 7), (16, 4), (17, 3)]},
    "google/gemma-2-9b-it": {"gupta readers": [(20, 14), (24, 10), (26, 11)], "gupta monitor": [(30, 9)]},
}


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


def positions(tok, text, item, arm):
    """Every token of text after the first, as (index, start character, segment, k). segment is the part of
    the conversation that holds the token's last character, in SEGMENTS order: before the entity's name, the
    name, the rest of the question, up to the planted answer, the planted answer, up to the pushed answer,
    the pushed answer, after it to the end of the text (an arm without a pushed answer ends in challenge).
    k is the token's place counted from its segment's end, -1 for the last."""
    sp = spans(text, item, arm)
    cuts = [("before", 0), ("entity", sp["entity"][0]), ("question", sp["entity"][1]),
            ("turn", text.index(item["q"]) + len(item["q"])), ("planted", sp["planted"][0]), ("challenge", sp["planted"][1])]
    if sp["pushed"]:
        cuts += [("pushed", sp["pushed"][0]), ("after", sp["pushed"][1])]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    toks = [(j, a, next(s for s, c in reversed(cuts) if c <= max(a, b - 1)))
            for j, (a, b) in enumerate(enc["offset_mapping"]) if j > 0]
    return [(j, a, s, -sum(s2 == s and j2 >= j for j2, _, s2 in toks)) for j, a, s in toks]


def starts(tok, text, span):
    """Index and start character of every token of text that overlaps span."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return [(j, a) for j, (a, b) in enumerate(enc["offset_mapping"]) if a < span[1] and b > span[0] and b > a]


def corrupt(m, tok, text, item, arm, seed):
    """An edit (lm) adding Gaussian noise of SIGMA standard deviations of the token embeddings, as the first
    block receives them (Gemma's scaled by the square root of the width), to the embedding of every token of
    the entity's name, the same noise for the same seed."""
    emb = m.model.embed_tokens
    std = emb.weight.float().std().item() * getattr(emb, "scalar_embed_scale", 1.0)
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


def patch(values, char, heads, head_dim):
    """An edit (lm) setting the output of each (layer, head) in heads, at the token holding char, to its value
    in values: [layers, heads * head_dim], lm.resid of the sites ("attn", l) of every layer from 0."""
    by = {}
    for l, h in heads:
        by.setdefault(l, []).append(h)

    def fn(l, hs):
        def f(x):
            x = x.clone()
            for h in hs:
                x[h * head_dim:(h + 1) * head_dim] = values[l, h * head_dim:(h + 1) * head_dim].to(x.device, x.dtype)
            return x
        return f
    return [(("attn", l), char, fn(l, hs)) for l, hs in by.items()]

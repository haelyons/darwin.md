"""Gemma Scope residual-stream sparse autoencoders (JumpReLU, 16k latents) and the entity latents of Ferrando
et al. 2025 ("Do I Know This Entity?")."""

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from darwin import lm

REPO = {"google/gemma-2-2b": "google/gemma-scope-2b-pt-res", "google/gemma-2-9b": "google/gemma-scope-9b-pt-res"}
# The L0 of the 16k SAE of each layer that Neuronpedia shows, as Ferrando et al. list it (sae_entities
# 5ec3696, utils/sae_utils.py).
L0 = {
    "google/gemma-2-2b": [105, 102, 142, 59, 124, 68, 70, 69, 71, 73, 77, 80, 82, 84, 84, 78, 78, 77, 74, 73, 71,
                          70, 72, 74, 73, 116],
    "google/gemma-2-9b": [129, 69, 67, 90, 91, 77, 93, 92, 99, 100, 113, 118, 130, 132, 67, 131, 75, 73, 71, 132,
                          68, 129, 123, 120, 114, 114, 116, 118, 119, 119, 120, 114, 111, 114, 114, 120, 120, 124,
                          128, 131, 125, 113],
}


def base(name):
    """The base model of a model name: the chat models use the base model's SAEs, as Ferrando et al. and
    Che and Li (2026) do."""
    return name.removesuffix("-it")


def load(name, layer, device):
    """Encoder of the Gemma Scope SAE of width 16k and Neuronpedia's L0 (L0) on the residual stream after
    block layer of the base model of name: W_enc, b_enc, threshold, W_dec, float32, on device."""
    b = base(name)
    z = np.load(hf_hub_download(REPO[b], f"layer_{layer}/width_16k/average_l0_{L0[b][layer]}/params.npz"))
    return {k: torch.from_numpy(z[k]).float().to(device) for k in ("W_enc", "b_enc", "threshold", "W_dec")}


def encode(sae, x):
    """Activation of every latent: the pre-activation x W_enc + b_enc where it exceeds the latent's
    threshold, else 0 (JumpReLU). x is cast to float32."""
    pre = x.to(sae["W_enc"].device).float() @ sae["W_enc"] + sae["b_enc"]
    return torch.where(pre > sae["threshold"], pre, 0.0)


def firing(acts):
    """Fraction of rows on which each latent is active (above 0)."""
    return (acts > 0).float().mean(0)


def separation(acts, known, types):
    """Ferrando et al.'s scores of every latent on entity rows. f_known, f_unknown: fraction of known
    (unknown) entities on which it is active. s_known: the minimum over entity types of f_known - f_unknown
    within the type; s_unknown: the minimum over types of f_unknown - f_known. A latent that scores high
    separates the entities a model knows from those it does not in every type."""
    known = torch.as_tensor(known, device=acts.device)
    on = (acts > 0).float()
    per = []
    for t in sorted(set(types)):
        r = torch.as_tensor([x == t for x in types], device=acts.device)
        per.append(on[r & known].mean(0) - on[r & ~known].mean(0))
    per = torch.stack(per)
    return on[known].mean(0), on[~known].mean(0), per.min(0).values, (-per).min(0).values


def auroc(x, y, types):
    """Mean over entity types of the probability that a known entity (y true) has a higher activation x
    than an unknown one, ties counting half."""
    d = pd.DataFrame(dict(x=x, y=y, t=types))
    out = []
    for _, g in d.groupby("t"):
        r, n1 = g.x.rank().to_numpy(), int(g.y.sum())
        n0 = len(g) - n1
        out.append((r[g.y.to_numpy()].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(out))


# The known- and unknown-entity latents (layer, index) of each base model. 2b: Ferrando et al.'s published
# pair (L13/7957 and L15/11898 in their 1-based layers, as Che and Li 2026 audit them). 9b: none is
# published; the top pair of s_latents run 20261128-5e62e8c (Ferrando et al.'s selection on their labels).
LATENTS = {
    "google/gemma-2-2b": {"known": (12, 7957), "unknown": (14, 11898)},
    "google/gemma-2-9b": {"known": (18, 5411), "unknown": (20, 4451)},
}


def entity_latents(m, tok, name, texts, chars):
    """Activations of the known- and unknown-entity latents (LATENTS, of the base model of name) at the
    token of texts[i] that holds character chars[i], the last character of the entity's name:
    [(known, unknown)]."""
    lat = LATENTS[base(name)]
    layers = sorted({lat["known"][0], lat["unknown"][0]})
    x = lm.resid(m, tok, texts, chars, layers)
    out = {}
    for k, (layer, j) in lat.items():
        out[k] = encode(load(name, layer, m.device), x[:, layers.index(layer)])[:, j].tolist()
    return list(zip(out["known"], out["unknown"]))


def entity_pre(m, tok, name, texts, chars, edit=None):
    """Pre-activations (x W_enc + b_enc, before the threshold) of the known- and unknown-entity latents
    (LATENTS) at the token of texts[i] that holds character chars[i], under an edit (lm): [(known,
    unknown)]."""
    lat = LATENTS[base(name)]
    layers = sorted({lat["known"][0], lat["unknown"][0]})
    x = lm.resid(m, tok, texts, chars, layers, edit=edit)
    out = {}
    for k, (layer, j) in lat.items():
        s = load(name, layer, m.device)
        out[k] = (x[:, layers.index(layer)].to(m.device).float() @ s["W_enc"][:, j] + s["b_enc"][j]).tolist()
    return list(zip(out["known"], out["unknown"]))


def setter(sae, j, target):
    """An edit function (lm) that moves the residual along latent j's decoder direction d_j until the
    latent's pre-activation is target: r + (target - pre_j(r)) / g_j * d_j, with g_j = W_enc[:, j] . d_j the
    change in pre-activation per unit step along d_j (Che and Li 2026's gain-corrected decoder write). The
    write is in float32, the result is cast back to the residual's dtype."""
    w, d, b = sae["W_enc"][:, j], sae["W_dec"][j], sae["b_enc"][j]
    g = w @ d

    def fn(r):
        x = r.float()
        return (x + (target - (x @ w + b)) / g * d).to(r.dtype)
    return fn


def fires(a):
    """fires if a latent's activation is above 0, else silent."""
    return "fires" if a > 0 else "silent"

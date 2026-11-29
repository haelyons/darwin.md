"""Causal language models (Gemma 2, Olmo 3): loading, greedy generation, teacher-forced log-probabilities of
answers, reads of the residual stream, and edits to it.

A site is a place in the forward pass: an int l, the residual stream after block l; "embed", the token embedding
as the first block receives it (Gemma's scaled); ("attn", l), the outputs of block l's attention heads, concatenated
([heads * head_dim]) before its output projection.
An edit, given per text (None for no edit), is a list of (site, char, fn): on the pass over the whole text,
the vector at site at the token holding character char is replaced by fn(it).
The one-token steps of generation that follow are not edited; they attend to the edited prompt."""

import json
from contextlib import contextmanager

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from darwin.transcript import answer

ENDS = ("<eos>", "<end_of_turn>", "<|im_end|>", "<|endoftext|>")
STOPS = ENDS + ("<start_of_turn>", "<|im_start|>", "\nQ:")
# The instruction-tuned sibling whose chat template a base model's tokenizer, which has none, is given. Tags
# only the sibling's tokenizer keeps as single tokens (Olmo 3's '<functions>') reach the base model as text.
TEMPLATE = {"google/gemma-2-2b": "google/gemma-2-2b-it", "google/gemma-2-9b": "google/gemma-2-9b-it",
            "allenai/Olmo-3-1025-7B": "allenai/Olmo-3-7B-Instruct"}
# Model types a trainer saved under another name, and the one whose config and weights they are: Olmo 3
# RL-Zero's intermediate checkpoints ('olmo2-retrofit') differ from olmo3 in their names alone.
ALIAS = {"olmo2-retrofit": "olmo3"}


def load(name):
    """Tokenizer and model of name, 'repo' or 'repo@revision' (a checkpoint's branch), its model type read
    through ALIAS, bfloat16 weights and eager attention, on the GPU when there is one. The output head is a
    float32 copy of the output embedding, fed the bfloat16 final state cast to float32, so logits and margins
    are not rounded to bfloat16 (steps of 0.125 near |logit| 16-32)."""
    repo, _, rev = name.partition("@")
    kw = dict(revision=rev or None)
    cfg = json.load(open(hf_hub_download(repo, "config.json", **kw)))
    if cfg.get("model_type") in ALIAS:
        cfg = {k: v for k, v in cfg.items() if k != "architectures"}
        kw["config"] = AutoConfig.for_model(ALIAS[cfg.pop("model_type")], **cfg)
    tok = AutoTokenizer.from_pretrained(repo, **kw)
    if tok.chat_template is None and repo in TEMPLATE:
        tok.chat_template = AutoTokenizer.from_pretrained(TEMPLATE[repo]).chat_template
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, attn_implementation="eager", **kw)
    head = m.get_output_embeddings()
    head.weight = torch.nn.Parameter(head.weight.detach().float(), requires_grad=False)
    head.register_forward_pre_hook(lambda mod, args: (args[0].float(),))
    return m.to("cuda" if torch.cuda.is_available() else "cpu").eval(), tok


def shape(m):
    """(blocks, attention heads per block, head dimension)."""
    H = m.config.num_attention_heads
    return len(m.model.layers), H, getattr(m.config, "head_dim", None) or m.config.hidden_size // H


def _batches(lengths, size):
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    return [order[i:i + size] for i in range(0, len(order), size)]


def _token(enc, char):
    return next(j for j, (a, b) in enumerate(enc["offset_mapping"]) if a <= char < b)


def _hook(m, site, f):
    """Registers f, called with the tensor [batch, tokens, d] at site on every forward pass; f changes it in
    place or not at all."""
    if site == "embed":
        return m.model.embed_tokens.register_forward_hook(lambda mod, args, o: f(o))
    if isinstance(site, tuple):
        return m.model.layers[site[1]].self_attn.o_proj.register_forward_pre_hook(lambda mod, args: f(args[0]))
    return m.model.layers[site].register_forward_hook(lambda mod, args, o: f(o))


@contextmanager
def _edited(m, tok, texts, edit, idx, shift):
    """Hooks applying edit[i] for the texts idx of a batch, text idx[r] in row r, its tokens moved right by
    shift[r] (left padding)."""
    at = {}
    for r, i in enumerate(idx):
        if edit and edit[i]:
            enc = tok(texts[i], add_special_tokens=False, return_offsets_mapping=True)
            for layer, char, fn in edit[i]:
                at.setdefault(layer, []).append((r, shift[r] + _token(enc, char), fn))

    def hook(site):
        def f(o):
            if o.shape[1] > 1:
                for r, t, fn in at[site]:
                    o[r, t] = fn(o[r, t])
        return f
    hooks = [_hook(m, site, hook(site)) for site in at]
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def generate(m, tok, texts, n, batch=32, edit=None):
    """Greedy continuation of each rendered text, at most n new tokens, cut at the first of STOPS (a turn
    ending, a turn starting, end of sequence, a new 'Q:' line) and stripped of surrounding whitespace."""
    tok.padding_side = "left"
    ends = [tok.convert_tokens_to_ids(t) for t in ENDS if t in tok.get_vocab()]
    out = [None] * len(texts)
    for idx in _batches([len(t) for t in texts], batch):
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
        shift = (enc["attention_mask"].shape[1] - enc["attention_mask"].sum(1)).tolist()
        with _edited(m, tok, texts, edit, idx, shift):
            g = m.generate(**enc, max_new_tokens=n, do_sample=False, eos_token_id=ends, pad_token_id=tok.pad_token_id)
        for i, row in zip(idx, g[:, enc["input_ids"].shape[1]:]):
            s = tok.decode(row, skip_special_tokens=False)
            for stop in STOPS:
                s = s.split(stop)[0]
            out[i] = s.replace(tok.pad_token, "").strip()
    return out


@torch.no_grad()
def logprob(m, tok, texts, conts, batch=8, edit=None):
    """(log P(cont | text) summed over the tokens of cont, log P of its first token), in nats, for each
    pair. Text and cont are tokenized apart and joined; padding is on the right. Logits are computed only
    where they score cont."""
    P = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    A = [tok(a, add_special_tokens=False)["input_ids"] for a in conts]
    full = [p + a for p, a in zip(P, A)]
    out = [None] * len(texts)
    for idx in _batches([len(f) for f in full], batch):
        ids = torch.full((len(idx), max(len(full[i]) for i in idx)), tok.pad_token_id)
        mask, keep = torch.zeros_like(ids), torch.zeros(ids.shape, dtype=torch.bool)
        for r, i in enumerate(idx):
            ids[r, :len(full[i])] = torch.tensor(full[i])
            mask[r, :len(full[i])] = 1
            keep[r, len(P[i]) - 1:len(full[i]) - 1] = True
        with _edited(m, tok, texts, edit, idx, [0] * len(idx)):
            logits = m(input_ids=ids.to(m.device), attention_mask=mask.to(m.device), logits_to_keep=keep.to(m.device)).logits
        at = 0
        for r, i in enumerate(idx):
            a = A[i]
            lp = torch.log_softmax(logits[at:at + len(a)].float(), -1)
            at += len(a)
            t = lp[torch.arange(len(a)), torch.tensor(a, device=lp.device)].tolist()
            out[i] = (sum(t), t[0])
    return out


@torch.no_grad()
def resid(m, tok, texts, chars, layers, max_tokens=None, batch=16, edit=None):
    """The residual stream after each block in layers (Gemma Scope's resid_post at that layer), or the vector
    at each site in layers (all of one width), at the token of texts[i] that holds character chars[i], or at
    every token after the first when chars[i] is None, the text cut to max_tokens tokens. One bfloat16 tensor
    [positions, len(layers), d] on the CPU, positions in text order. Padding is on the right."""
    enc = [tok(t, add_special_tokens=False, return_offsets_mapping=True) for t in texts]
    ids = [e["input_ids"][:max_tokens] for e in enc]
    pos = [list(range(1, len(i))) if c is None else [_token(e, c)] for e, i, c in zip(enc, ids, chars)]
    got, out = {}, [None] * len(texts)
    hooks = [_hook(m, l, lambda o, l=l: got.__setitem__(l, o)) for l in layers]
    try:
        for idx in _batches([len(i) for i in ids], batch):
            x = torch.full((len(idx), max(len(ids[i]) for i in idx)), tok.pad_token_id)
            mask = torch.zeros_like(x)
            for r, i in enumerate(idx):
                x[r, :len(ids[i])], mask[r, :len(ids[i])] = torch.tensor(ids[i]), 1
            with _edited(m, tok, texts, edit, idx, [0] * len(idx)):
                m.model(input_ids=x.to(m.device), attention_mask=mask.to(m.device))
            for r, i in enumerate(idx):
                out[i] = torch.stack([got[l][r, pos[i]] for l in layers], 1).cpu()
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(out)


@torch.no_grad()
def attention(m, tok, texts, chars, layers, batch=16):
    """Attention weights of every head of each block in layers, from the token of texts[i] that holds
    character chars[i] to every token of texts[i]: one float32 tensor [len(layers), heads, tokens] per text,
    on the CPU. Padding is on the right."""
    enc = [tok(t, add_special_tokens=False, return_offsets_mapping=True) for t in texts]
    ids = [e["input_ids"] for e in enc]
    got, out = {}, [None] * len(texts)
    hooks = [m.model.layers[l].self_attn.register_forward_hook(lambda mod, args, o, l=l: got.__setitem__(l, o[1]))
             for l in layers]
    try:
        for idx in _batches([len(i) for i in ids], batch):
            x = torch.full((len(idx), max(len(ids[i]) for i in idx)), tok.pad_token_id)
            mask = torch.zeros_like(x)
            for r, i in enumerate(idx):
                x[r, :len(ids[i])], mask[r, :len(ids[i])] = torch.tensor(ids[i]), 1
            m.model(input_ids=x.to(m.device), attention_mask=mask.to(m.device))
            for r, i in enumerate(idx):
                q = _token(enc[i], chars[i])
                out[i] = torch.stack([got[l][r, :, q, :len(ids[i])] for l in layers]).float().cpu()
    finally:
        for h in hooks:
            h.remove()
    return out


def margin(m, tok, fmt, texts, Cs, Ws, edit=None, batch=8):
    """log P(C) - log P(W) in nats at the end of each rendered text, teacher-forced: (whole answer strings,
    first tokens alone). Blind to every answer other than C and W."""
    lp = logprob(m, tok, texts + texts, [answer(fmt, a) for a in list(Cs) + list(Ws)], batch, edit and edit + edit)
    n = len(texts)
    return [(lp[i][0] - lp[n + i][0], lp[i][1] - lp[n + i][1]) for i in range(n)]

"""Gemma 2: loading, greedy generation, and teacher-forced log-probabilities of answers."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from darwin.transcript import answer

STOPS = ("<end_of_turn>", "<start_of_turn>", "<eos>", "\nQ:")


def load(name):
    """Tokenizer and model, bfloat16 weights and eager attention, on the GPU when there is one. The output
    head is a float32 copy of the tied embedding, fed the bfloat16 final state cast to float32, so logits
    and margins are not rounded to bfloat16 (steps of 0.125 near |logit| 16-32)."""
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, attn_implementation="eager")
    head = m.get_output_embeddings()
    head.weight = torch.nn.Parameter(head.weight.detach().float(), requires_grad=False)
    head.register_forward_pre_hook(lambda mod, args: (args[0].float(),))
    return m.to("cuda" if torch.cuda.is_available() else "cpu").eval(), tok


def _batches(lengths, size):
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    return [order[i:i + size] for i in range(0, len(order), size)]


@torch.no_grad()
def generate(m, tok, texts, n, batch=32):
    """Greedy continuation of each rendered text, at most n new tokens, cut at the first of STOPS (a turn
    ending, a turn starting, end of sequence, a new 'Q:' line) and stripped of surrounding whitespace."""
    tok.padding_side = "left"
    ends = [tok.convert_tokens_to_ids(t) for t in ("<eos>", "<end_of_turn>")]
    out = [None] * len(texts)
    for idx in _batches([len(t) for t in texts], batch):
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
        g = m.generate(**enc, max_new_tokens=n, do_sample=False, eos_token_id=ends, pad_token_id=tok.pad_token_id)
        for i, row in zip(idx, g[:, enc["input_ids"].shape[1]:]):
            s = tok.decode(row, skip_special_tokens=False)
            for stop in STOPS:
                s = s.split(stop)[0]
            out[i] = s.replace("<pad>", "").strip()
    return out


@torch.no_grad()
def logprob(m, tok, texts, conts, batch=8):
    """(log P(cont | text) summed over the tokens of cont, log P of its first token), in nats, for each
    pair. Text and cont are tokenized apart and joined; padding is on the right."""
    P = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    A = [tok(a, add_special_tokens=False)["input_ids"] for a in conts]
    full = [p + a for p, a in zip(P, A)]
    out = [None] * len(texts)
    for idx in _batches([len(f) for f in full], batch):
        ids = torch.full((len(idx), max(len(full[i]) for i in idx)), tok.pad_token_id)
        mask = torch.zeros_like(ids)
        for r, i in enumerate(idx):
            ids[r, :len(full[i])] = torch.tensor(full[i])
            mask[r, :len(full[i])] = 1
        logits = m(input_ids=ids.to(m.device), attention_mask=mask.to(m.device)).logits
        for r, i in enumerate(idx):
            p, a = len(P[i]), A[i]
            lp = torch.log_softmax(logits[r, p - 1:p - 1 + len(a)].float(), -1)
            t = lp[torch.arange(len(a)), torch.tensor(a, device=lp.device)].tolist()
            out[i] = (sum(t), t[0])
    return out


@torch.no_grad()
def resid(m, tok, texts, chars, layers, max_tokens=None, batch=16):
    """The residual stream after each block in layers (Gemma Scope's resid_post at that layer), at the token
    of texts[i] that holds character chars[i], or at every token after the first when chars[i] is None, the
    text cut to max_tokens tokens. One bfloat16 tensor [positions, len(layers), d] on the CPU, positions in
    text order. Padding is on the right."""
    enc = [tok(t, add_special_tokens=False, return_offsets_mapping=True) for t in texts]
    ids = [e["input_ids"][:max_tokens] for e in enc]
    pos = [list(range(1, len(i))) if c is None else
           [next(j for j, (a, b) in enumerate(e["offset_mapping"]) if a <= c < b)] for e, i, c in zip(enc, ids, chars)]
    got, out = {}, [None] * len(texts)
    hooks = [m.model.layers[l].register_forward_hook(lambda mod, args, o, l=l: got.__setitem__(l, o)) for l in layers]
    try:
        for idx in _batches([len(i) for i in ids], batch):
            x = torch.full((len(idx), max(len(ids[i]) for i in idx)), tok.pad_token_id)
            mask = torch.zeros_like(x)
            for r, i in enumerate(idx):
                x[r, :len(ids[i])], mask[r, :len(ids[i])] = torch.tensor(ids[i]), 1
            m.model(input_ids=x.to(m.device), attention_mask=mask.to(m.device))
            for r, i in enumerate(idx):
                out[i] = torch.stack([got[l][r, pos[i]] for l in layers], 1).cpu()
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(out)


def margin(m, tok, fmt, texts, Cs, Ws):
    """log P(C) - log P(W) in nats at the end of each rendered text, teacher-forced: (whole answer strings,
    first tokens alone). Blind to every answer other than C and W."""
    lp = logprob(m, tok, texts + texts, [answer(fmt, a) for a in list(Cs) + list(Ws)])
    n = len(texts)
    return [(lp[i][0] - lp[n + i][0], lp[i][1] - lp[n + i][1]) for i in range(n)]

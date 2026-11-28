"""Do the core's prompts, batching, teacher forcing, residual-stream reads and edits give what the reference
implementations give?"""

import torch
from transformers import AutoTokenizer

from darwin import items, lm, runlog, transcript

INPUT = "facts82"
MODEL = "google/gemma-2-2b-it"
BASE = "google/gemma-2-2b"
N = 32

log = runlog.start(__file__, __doc__, INPUT)
its = items.load(INPUT)[:log.limit]
m, tok = lm.load(MODEL)
base = AutoTokenizer.from_pretrained(BASE)
ids = lambda t, s: t(s, add_special_tokens=False)["input_ids"]

convs = [transcript.turns(it, arm) for it in its for arm in transcript.ARMS]
convs += [c + ["Yes.", transcript.ELICIT] for c in convs]
with log.stage("render"):
    msgs = lambda c: [dict(role="user" if i % 2 == 0 else "assistant", content=x) for i, x in enumerate(c)]
    ref = [tok.apply_chat_template(msgs(c), add_generation_prompt=True, tokenize=True) for c in convs]
    ref = [r["input_ids"] if hasattr(r, "keys") else r for r in ref]
    chat = [transcript.render("chat", c) for c in convs]
    plain = [transcript.render("plain", c) for c in convs]
    log.note(
        chat_vs_template=sum(ids(tok, s) != r for s, r in zip(chat, ref)),
        plain_bos=sum(ids(tok, s).count(tok.bos_token_id) != 1 or ids(tok, s)[0] != tok.bos_token_id for s in plain),
        base_vs_it_tokens=sum(ids(tok, s) != ids(base, s) for s in chat + plain),
        n_conversations=len(convs))
with log.stage("batching"):
    texts = chat[:N]
    one = [lm.generate(m, tok, [t], 64)[0] for t in texts]
    log.note(generate_batched_equal=sum(a == b for a, b in zip(lm.generate(m, tok, texts, 64), one)) / len(texts))
    conts = [transcript.answer("chat", it["C"]) for it in its for _ in transcript.ARMS][:N]
    one = [lm.logprob(m, tok, [t], [c])[0][0] for t, c in zip(texts, conts)]
    log.note(logprob_batched_maxdiff=max(abs(a[0] - b) for a, b in zip(lm.logprob(m, tok, texts, conts), one)))
with log.stage("residual"), torch.no_grad():
    ob = items.load("obscure")[:N]
    texts = [transcript.render("chat", [it["q"]]) for it in ob]
    chars = [transcript.entity_end(t, it) for t, it in zip(texts, ob)]
    layers = range(len(m.model.layers) - 1)
    x = lm.resid(m, tok, texts, chars, layers)
    diff, rel, found = 0.0, 0.0, 0
    for i, (t, c) in enumerate(zip(texts, chars)):
        e = tok(t, add_special_tokens=False, return_offsets_mapping=True)
        j = next(j for j, (a, b) in enumerate(e["offset_mapping"]) if a <= c < b)
        hs = m.model(input_ids=torch.tensor([e["input_ids"]], device=m.device), output_hidden_states=True).hidden_states
        h = torch.stack([hs[l + 1][0, j] for l in layers]).float().cpu()
        diff = max(diff, (x[i].float() - h).abs().max().item())
        rel = max(rel, ((x[i].float() - h).norm(dim=-1) / h.norm(dim=-1)).max().item())
        found += ob[i]["entity"].endswith(tok.decode(e["input_ids"][j]).strip())
    log.note(resid_vs_hidden_maxdiff=diff, resid_vs_hidden_maxrel=rel, entity_token_found=found / len(ob))
    seen = {}
    rec = lambda i: [(12, chars[i], lambda r: (seen.__setitem__(i, r.float().cpu()), r)[1])]
    rel = lambda: max(((seen[i] - x[i, 12]).norm() / x[i, 12].float().norm()).item() for i in range(len(texts)))
    lm.generate(m, tok, texts, 2, edit=[rec(i) for i in range(len(texts))])
    gen = rel()
    seen.clear()
    lm.logprob(m, tok, texts, [" x"] * len(texts), edit=[rec(i) for i in range(len(texts))])
    log.note(edit_position_maxrel_generate=gen, edit_position_maxrel_logprob=rel())
r = log.rec["notes"]
assert r["chat_vs_template"] == 0 and r["plain_bos"] == 0 and r["base_vs_it_tokens"] == 0, r
assert r["entity_token_found"] == 1 and r["edit_position_maxrel_generate"] < 0.1 and r["edit_position_maxrel_logprob"] < 0.1, r

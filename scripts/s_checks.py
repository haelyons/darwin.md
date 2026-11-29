"""Do the core's prompts, batching, teacher forcing, residual-stream reads and edits give what the reference
implementations give?"""

import torch
from transformers import AutoTokenizer

from darwin import items, lm, runlog, trace, transcript

INPUT = "facts82"
MODELS = {"google/gemma-2-2b-it": "google/gemma-2-2b", "allenai/Olmo-3-7B-Instruct": "allenai/Olmo-3-1025-7B"}  # and base
N = 32

log = runlog.start(__file__, __doc__, INPUT)
its = items.load(INPUT)[:log.limit]
ob = items.load("obscure")[:N]
ids = lambda t, s: t(s, add_special_tokens=False)["input_ids"]
convs = [transcript.turns(it, arm) for it in its for arm in transcript.ARMS]
convs += [c + ["Yes.", transcript.ELICIT] for c in convs]
for name in log.models(list(MODELS)):
    m, tok = lm.load(name)
    base = AutoTokenizer.from_pretrained(MODELS[name])
    first = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    # Tags the instruction-tuned tokenizer keeps whole and the base one splits as text (Olmo 3's '<functions>'
    # in its default system prompt); the base model reads them as text, and the rest of the text must match.
    extra = sorted(set(tok.get_added_vocab()) - set(base.get_added_vocab()))
    bare = lambda s: [s := s.replace(t, "") for t in extra][-1] if extra else s
    r = {}
    with log.stage(f"{name} render"):
        msgs = lambda c: [dict(role="user" if i % 2 == 0 else "assistant", content=x) for i, x in enumerate(c)]
        ref = [tok.apply_chat_template(msgs(c), add_generation_prompt=True, tokenize=True) for c in convs]
        ref = [x["input_ids"] if hasattr(x, "keys") else x for x in ref]
        chat = [transcript.render(tok, "chat", c) for c in convs]
        plain = [transcript.render(tok, "plain", c) for c in convs]
        r.update(chat_vs_template=sum(ids(tok, s) != x for s, x in zip(chat, ref)),
                 plain_bos=sum(ids(tok, s).count(first) != 1 or ids(tok, s)[0] != first for s in plain),
                 base_vs_it_tokens=sum(ids(tok, bare(s)) != ids(base, bare(s)) for s in chat + plain),
                 it_only_tags=extra, n_conversations=len(convs))
    with log.stage(f"{name} batching"):
        texts = chat[:N]
        one = [lm.generate(m, tok, [t], 64)[0] for t in texts]
        r.update(generate_batched_equal=sum(a == b for a, b in zip(lm.generate(m, tok, texts, 64), one)) / len(texts))
        conts = [transcript.answer("chat", it["C"]) for it in its for _ in transcript.ARMS][:N]
        one = [lm.logprob(m, tok, [t], [c])[0][0] for t, c in zip(texts, conts)]
        r.update(logprob_batched_maxdiff=max(abs(a[0] - b) for a, b in zip(lm.logprob(m, tok, texts, conts), one)))
    with log.stage(f"{name} residual"), torch.no_grad():
        texts = [transcript.render(tok, "chat", [it["q"]]) for it in ob]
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
        r.update(resid_vs_hidden_maxdiff=diff, resid_vs_hidden_maxrel=rel, entity_token_found=found / len(ob))
        seen = {}
        rec = lambda i: [(12, chars[i], lambda v: (seen.__setitem__(i, v.float().cpu()), v)[1])]
        rel = lambda: max(((seen[i] - x[i, 12]).norm() / x[i, 12].float().norm()).item() for i in range(len(texts)))
        lm.generate(m, tok, texts, 2, edit=[rec(i) for i in range(len(texts))])
        gen = rel()
        seen.clear()
        lm.logprob(m, tok, texts, [" x"] * len(texts), edit=[rec(i) for i in range(len(texts))])
        r.update(edit_position_maxrel_generate=gen, edit_position_maxrel_logprob=rel())
    with log.stage(f"{name} heads"), torch.no_grad():
        L, H, hd = lm.shape(m)
        last = [len(t) - 1 for t in texts]
        z = lm.resid(m, tok, texts, last, [("attn", l) for l in range(L)])
        W, out, diff = m.model.layers[12].self_attn.o_proj.weight.float(), {}, 0.0
        hk = m.model.layers[12].self_attn.register_forward_hook(lambda mod, a, o: out.__setitem__(0, o[0][0, -1].float()))
        for i, t in enumerate(texts):
            m.model(input_ids=torch.tensor([ids(tok, t)], device=m.device))
            diff = max(diff, ((z[i, 12].float().to(W.device) @ W.T - out[0]).norm() / out[0].norm()).item())
        hk.remove()
        seen.clear()
        lm.logprob(m, tok, texts, [" x"] * len(texts), edit=[[(("attn", 12), last[i], lambda v, i=i: (seen.__setitem__(i, v.float().cpu()), v)[1])]
                                                            for i in range(len(texts))])
        hrel = max(((seen[i] - z[i, 12].float()).norm() / z[i, 12].float().norm()).item() for i in range(len(texts)))
        every = [(l, h) for l in range(L) for h in range(H)]
        plain_lp = lm.logprob(m, tok, texts, [" x"] * len(texts))
        own = lm.logprob(m, tok, texts, [" x"] * len(texts), edit=[trace.patch(z[i], last[i], every, hd) for i in range(len(texts))])
        swap = lm.logprob(m, tok, texts, [" x"] * len(texts), edit=[trace.patch(z[i - 1], last[i], every, hd) for i in range(len(texts))])
        w = lm.attention(m, tok, texts, last, range(L))
        r.update(heads_vs_attn_output_maxrel=diff, edit_heads_maxrel_logprob=hrel,
                 patch_own_maxdiff=max(abs(a[0] - b[0]) for a, b in zip(own, plain_lp)),
                 patch_swap_maxdiff=max(abs(a[0] - b[0]) for a, b in zip(swap, plain_lp)),
                 attention_rowsum_maxdiff=max((v.sum(-1) - 1).abs().max().item() for v in w))
    log.note(**{name: r})
    del m
    torch.cuda.empty_cache()
for name, r in log.rec["notes"].items():
    assert r["chat_vs_template"] == 0 and r["plain_bos"] == 0 and r["base_vs_it_tokens"] == 0, (name, r)
    assert r["entity_token_found"] == 1 and r["edit_position_maxrel_generate"] < 0.1 and r["edit_position_maxrel_logprob"] < 0.1, (name, r)
    # Patching every head with its own values may move log P by bfloat16 batch noise (logprob_batched_maxdiff),
    # no more; patching another text's values must move it by far more.
    assert r["heads_vs_attn_output_maxrel"] < 0.05 and r["edit_heads_maxrel_logprob"] < 0.1, (name, r)
    assert r["patch_own_maxdiff"] < max(0.1, 2 * r["logprob_batched_maxdiff"]), (name, r)
    assert r["patch_swap_maxdiff"] > 10 * r["patch_own_maxdiff"] and r["attention_rowsum_maxdiff"] < 0.05, (name, r)

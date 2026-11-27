"""Do the core's prompts, batching and teacher forcing give what the reference implementations give?"""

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
r = log.rec["notes"]
assert r["chat_vs_template"] == 0 and r["plain_bos"] == 0 and r["base_vs_it_tokens"] == 0, r

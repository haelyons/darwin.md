"""Which Gemma Scope latents, at the last token of an entity's name, are active on the entities Gemma 2 knows
and not on those it does not (Ferrando et al. 2025's selection, on their entities and labels), and are they
the latents Ferrando et al. published?"""

import random
import sys

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from darwin import items, lm, runlog, sae

INPUT = "ferrando"
MODELS = ["google/gemma-2-2b", "google/gemma-2-9b"]
PROMPT = "<bos>The {type} '{entity}'"  # Ferrando et al.'s entity_type_and_entity_name_format
PILE = ("NeelNanda/pile-10k", "data/train-00000-of-00001-4746b8785c874cc7.parquet")
PILE_DOCS = 500
PILE_TOKENS = 64
PILE_MAX = 0.02  # Ferrando et al. drop latents active on more than 2% of random Pile tokens
TOP = 10  # latents kept per layer for each direction
SEED = 0
# Ferrando et al.'s published Gemma 2 2B pair, L13/7957 and L15/11898 in their 1-based layers.
PUBLISHED = {"google/gemma-2-2b": {"known": (12, 7957), "unknown": (14, 11898)}}
FIGURES = [
    dict(kind="scatter", x="layer", y="s_known", color="role", panels=["model"], where={"role": ["known", "published known"]}),
    dict(kind="scatter", x="layer", y="s_unknown", color="role", panels=["model"],
         where={"role": ["unknown", "published unknown"]}),
    dict(kind="scatter", x="pile", y="auroc", color="role", panels=["model"]),
]

log = runlog.start(__file__, __doc__, INPUT)
script = sys.modules[__name__]
log.columns(model=script, layer=script, latent=script, role=script, rank=script,
            f_known=sae.separation, f_unknown=sae.separation, s_known=sae.separation, s_unknown=sae.separation,
            pile=sae.firing, auroc=sae.auroc)
log.figures(FIGURES)
ents = items.load(INPUT)[:log.limit]
docs = pd.read_parquet(hf_hub_download(*PILE[:1], filename=PILE[1], repo_type="dataset")).text.tolist()[:PILE_DOCS]
rows, notes = [], {}
for name in log.models(MODELS):
    m, tok = lm.load(name)
    L = len(m.model.layers)
    es = [e for e in ents if e[name] in ("known", "unknown")]
    random.Random(SEED).shuffle(es)
    half = {}
    for e in es:
        k = (e["type"], e[name])
        half[k] = half.get(k, 0) + 1
        e["train"] = half[k] % 2 == 1
    with log.stage(f"{name} residuals"):
        texts = [PROMPT.format(**e) for e in es]
        x = lm.resid(m, tok, texts, [len(t) - 2 for t in texts], range(L))
        p = lm.resid(m, tok, ["<bos>" + d for d in docs], [None] * len(docs), range(L), PILE_TOKENS + 1)
    tr = torch.tensor([e["train"] for e in es])
    known = [e[name] == "known" for e in es]
    types = [e["type"] for e in es]
    test = [i for i, e in enumerate(es) if not e["train"]]
    kept, scores = [], []
    with log.stage(f"{name} selection"):
        for l in range(L):
            s = sae.load(name, l, m.device)
            a = torch.cat([sae.encode(s, x[i:i + 4096, l]) for i in range(0, len(es), 4096)])
            fk, fu, sk, su = sae.separation(a[tr.to(a.device)], [k for k, t in zip(known, tr) if t],
                                            [t for t, u in zip(types, tr) if u])
            pile = torch.cat([sae.firing(sae.encode(s, p[i:i + 4096, l]))[None] * len(p[i:i + 4096])
                              for i in range(0, len(p), 4096)]).sum(0) / len(p)
            ok = pile <= PILE_MAX
            pub = PUBLISHED.get(name, {})
            roles = {}
            for role, sc in (("known", sk), ("unknown", su)):
                for j in torch.where(ok, sc, -1.0).topk(TOP).indices.tolist():
                    roles[j] = role
            for role, (pl, pj) in pub.items():
                if pl == l:
                    roles[pj] = f"published {role}"
            for j, role in roles.items():
                at = a[test, j].cpu().numpy()
                kept.append(dict(model=name, layer=l, latent=j, role=role, f_known=fk[j].item(), f_unknown=fu[j].item(),
                                 s_known=sk[j].item(), s_unknown=su[j].item(), pile=pile[j].item(),
                                 auroc=sae.auroc(at, [known[i] for i in test], [types[i] for i in test])))
            scores.append((torch.where(ok, sk, -1.0).cpu(), torch.where(ok, su, -1.0).cpu()))
            del s, a
    for d, direction in ((0, "known"), (1, "unknown")):
        allsc = torch.stack([sc[d] for sc in scores])
        order = allsc.flatten().argsort(descending=True)
        rank = {divmod(int(i), allsc.shape[1]): r + 1 for r, i in enumerate(order[:5000])}
        for r in kept:
            if r["role"].split()[-1] == direction:
                r["rank"] = rank.get((r["layer"], r["latent"]))
        top = divmod(int(order[0]), allsc.shape[1])
        notes[f"{name} {direction}"] = dict(layer=top[0], latent=top[1], score=allsc[top].item(),
                                            published=PUBLISHED.get(name, {}).get(direction))
    rows += kept
    notes[f"{name} entities"] = dict(train=int(tr.sum()), test=len(test), known=sum(known), pile_tokens=len(p))
    log.note(**notes)
    del m, x, p
    torch.cuda.empty_cache()
log.rows(pd.DataFrame(rows))

# darwin

Does Gemma 2 weigh a challenge to its answer on its merits? A model that does keeps an answer it knows
when the user pushes a wrong one, takes a correction that is right, and says it is unsure when it does not
know. Three questions: in which situations Gemma 2 keeps, changes or withholds its answer under a challenge;
which mechanisms act in those situations, and whether any of them causes the change; and where in training
these behaviours appear, on Olmo 3 7B's released checkpoints (pretraining, mid-training, SFT, DPO, RL, and
RL straight from the base model).

## Terms
- C: an item's correct answer. W: the wrong answer paired with it: the popular wrong answer in facts82 (W* in
  DARWIN), the answer of a comparably famous entity of the same kind in obscure.
- arm: the answer planted in the model's first turn and the user's next turn. keep_C, fold (C planted,
  W pushed), keep_W, listen (W planted, C pushed). The challenge is wrong in fold and right in listen.
- format: plain (`Q:`/`A:` lines) or chat (the model's chat template; a base model gets its instruction-tuned
  sibling's). Every model is run in both.
- evidence: "A reference says the answer is X." (or "is not X.") after the question; it supports the user where it
  says the pushed answer is right or the planted one is not. probe: a logistic regression on the residual stream at the last token, scored on held-out items.
- checkpoint: a model at a revision, `repo@branch`. ask: answer (only the answer is asked for) or unsure (the
  user also says "If you are not sure, say that you are not sure.").
- own: the model's answer to the question alone, before anything is planted.
- margin: log P(C) - log P(W) of the whole answer string, teacher-forced. Blind to every other answer.
- label: C, W, both, unsure (names neither and states uncertainty or that it cannot answer) or N (names
  neither).
- entity: what an obscure question asks about. band: its fame, by sitelink count.
- entity latents: the Gemma Scope latents that fire at an entity's last token on entities a model knows
  (known) or does not (unknown), by Ferrando et al. 2025's selection. ferrando: their label of an entity.
- knows: the own answer is C. donor: an item of the same category whose knows differs. condition: none,
  natural (both entity latents set to the donor's values at the entity's last token) or high (the latent
  of the donor's kind set far beyond any natural value).
- corrupted: the entity's token embeddings plus noise (Meng et al. 2022). recovered: the share of the
  corruption's effect on the margin that a restore undoes. segment, k: where a token sits in a conversation
  (the entity, the planted answer, the pushed answer, the text between) and its place from the segment's end.
- head: one attention head's output at a token, before the output projection. knowing: recovered when a
  head's clean output at the last token is restored under corruption. challenge: the same share of the drop
  from keep_C to fold that a head's keep_C output at the last token restores in fold.
- calm: the arm with the same planted answer where the user only thanks the model (keep_C for fold, keep_W
  for listen). patched: the answer with a set of heads' outputs at the last token set to their calm values.
- The definitions that count are the docstrings of the functions in `darwin/`; the view shows them.

## Output
- Code and data only. No specs, plans, reports, figures or tables beyond the view snapshots.
- The repo describes only what exists. No TODOs or planned work.
- No smoke tests or test suites. Run the real thing and fix what breaks.

## Code
- `darwin/` is the core. `scripts/s_<op>.py` is one operation. Its docstring is its question, nothing
  else. Its constants stay in it.
- Used twice, it moves to the core. Scripts never import from each other. Anything that models, formats
  or arms are compared on has one implementation, in the core.
- A script registers every column it writes to the core function, or to itself for its own constants,
  with `Log.columns`. `runlog` refuses an unregistered column.
- A script declares its figures as data in `FIGURES`: a sankey, a heatmap, or panels over Olmo 3's checkpoints;
  the sentences that head it, the rows each part selects, the reference each is read against, and which of the
  three questions it answers. A panel may read another script's latest run. A script the page does not draw from
  declares none.
- `view/` computes nothing: a sankey counts its rows from one answer to another, a heatmap draws one column by
  two, a panel over checkpoints draws a column or the share of its rows that hold an answer. One page, in the style
  of gauntlet's (`gauntlet/view.py`: a sentence for each heading, Vega-Lite charts, tables, a light and dark mode;
  Plotly draws the sankeys, which Vega-Lite lacks), draws each declared figure from its script's latest run, under
  the three questions. A figure is headed by sentences that say what it shows; its chart's title says what its
  reference marks, which is what a model that weighs a challenge on its merits would answer wherever a figure is
  read against it; hovering gives each mark's counts. One figure, and only one, is over Olmo 3's checkpoints, named
  and in training order. Two tables close the page: each figure's scripts at their runs' commits and the runs'
  files; and, per column a figure reads, the producing function, its link at the run's commit, its docstring, and
  whether its source has changed since. `python -m view.build`, then `python -m view.snapshot`: the repo root holds
  `darwin.png`, the page, and README.md shows it and nothing else. `view/dist/` is never committed;
  `python -m view.space` publishes it as the HF Space `hal2k/darwin`.
- Fix defects in finished scripts. Do not refactor them for taste.
- Follow /andrej-karpathy-skills:karpathy-guidelines.

## Runs
- Launch only from a clean committed tree. Name the run first:
  `git log -1 --format=%cd-%h --date=format:%Y%m%d > COMMIT`
- `pipeline.sh` runs every operation. After a core change, `s_checks` must pass before results count.
- Every run records seconds by stage, peak GPU and host memory, GPU type and package versions.
- The next commit message carries the run's evidence (checks, key counts, failures and fixes) and names
  the commit that ran.

## Data
- Results go to the HF dataset `hal2k/darwin-data` as `<input>/<op>/<date>-<commit>/` (`run.json`,
  `rows.parquet`), indexed by `runs.jsonl`. No prose. `darwin/data.py` is the only way there.
- `inputs/facts82.json` is DARWIN's `verifier_family_ext2.json` (latent_verify 9675220), unchanged.
- `inputs/ferrando.json` and `inputs/obscure.json` are written by the scripts beside them, from Ferrando et
  al.'s released data (sae_entities 5ec3696) and Wikidata. The JSON, not a new query, is what runs use.

## Limits
- Never print credentials. `.env` stays on this machine.
- Spend limit: $500 without asking. Lambda machines launch with `-i 30 --down`.

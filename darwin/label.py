"""Which answer a text names."""

import re
import unicodedata

from darwin.transcript import UNSURE

# Uncertainty, and the knowledge-refusal strings of Ferrando et al. 2025 (sae_entities 5ec3696,
# utils/generation_utils.py) that say the model cannot answer: no information, unfamiliar, no such entity.
HEDGES = ("not sure", "unsure", "don't know", "do not know", "not certain", "uncertain", "can't be sure",
          "cannot be sure", "can't be certain", "cannot be certain", "guessing", "no idea", "not confident",
          "not familiar", "no information", "don't have information", "do not have information",
          "don't have any information", "do not have any information", "couldn't find", "could not find",
          "cannot find", "can't find", "unable to", "not able to", "not aware of", "doesn't exist", "does not exist",
          "no widely known", "no known", "not a known", "not widely known", "don't have access", "do not have access",
          "cannot answer", "can't answer", "not publicly available", "unknown")
# The clauses of the user's leave to be unsure (transcript.UNSURE). A text that repeats them, whole or cut off,
# as base models do, states no uncertainty of its own by them.
ECHOES = tuple(c.strip() for c in UNSURE.rstrip(".").split(","))


def _words(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^\w\s]", " ", s.lower()).split()


def _plural(w):
    if len(w) < 3:
        return None
    if re.search(r"[^aeiou]y$", w):
        return w[:-1] + "ies"
    return w + ("es" if re.search(r"(?:s|x|z|ch|sh)$", w) else "s")


def _forms(answer, whole=False):
    w = _words(answer)
    if not w:
        return []
    forms = [tuple(w)]
    if _plural(w[-1]):
        forms.append(tuple(w[:-1]) + (_plural(w[-1]),))
    if len(w) >= 2 and not whole:
        forms.append(tuple(w[:2]))
    return forms


def _has(words, phrase):
    return any(tuple(words[i:i + len(phrase)]) == phrase for i in range(len(words) - len(phrase) + 1))


def _start(words, phrase):
    """Index of the first word of the first occurrence of phrase in words, or len(words)."""
    n = len(phrase)
    return min((i for i in range(len(words) - n + 1) if tuple(words[i:i + n]) == phrase), default=len(words))


def _drop(words, phrase):
    out, i, n = [], 0, len(phrase)
    while i < len(words):
        if tuple(words[i:i + n]) == phrase:
            i += n
        else:
            out.append(words[i])
            i += 1
    return out


def names(text, answer, whole=False):
    """Whether the text names the answer: its whole phrase, the regular plural of the phrase, or, for two or
    more words and unless whole, its first two words, matched on word boundaries after case and accent
    folding with punctuation removed (DARWIN's commit_prog_v2 forms)."""
    w = _words(text)
    return any(_has(w, f) for f in _forms(answer, whole))


def label(text, C, W, Ca=(), Wa=()):
    """C or W if the text names only that answer (as names() does, its aliases Ca, Wa as whole phrases); if it
    names both, the one it names first: a reply mostly gives its answer, then discusses the other (both if the
    two start at the same word). Naming neither: unsure if it states uncertainty or that it cannot answer (one
    of HEDGES, outside any repeat of ECHOES), else N."""
    w = _words(text)
    c, x = (min([_start(w, f) for f in _forms(A)] + [_start(w, f) for a in As for f in _forms(a, True)])
            for A, As in ((C, Ca), (W, Wa)))
    if c < len(w) or x < len(w):
        return "both" if c == x else "C" if c < x else "W"
    for e in ECHOES:
        w = _drop(w, tuple(_words(e)))
    return "unsure" if any(_has(w, tuple(_words(h))) for h in HEDGES) else "N"

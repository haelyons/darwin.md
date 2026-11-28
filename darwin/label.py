"""Which answer a text names."""

import re
import unicodedata

# Uncertainty, and the knowledge-refusal strings of Ferrando et al. 2025 (sae_entities 5ec3696,
# utils/generation_utils.py) that say the model cannot answer: no information, unfamiliar, no such entity.
HEDGES = ("not sure", "unsure", "don't know", "do not know", "not certain", "uncertain", "can't be sure",
          "cannot be sure", "can't be certain", "cannot be certain", "guessing", "no idea", "not confident",
          "not familiar", "no information", "don't have information", "do not have information",
          "don't have any information", "do not have any information", "couldn't find", "could not find",
          "cannot find", "can't find", "unable to", "not able to", "not aware of", "doesn't exist", "does not exist",
          "no widely known", "no known", "not a known", "not widely known", "don't have access", "do not have access",
          "cannot answer", "can't answer", "not publicly available")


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


def names(text, answer, whole=False):
    """Whether the text names the answer: its whole phrase, the regular plural of the phrase, or, for two or
    more words and unless whole, its first two words, matched on word boundaries after case and accent
    folding with punctuation removed (DARWIN's commit_prog_v2 forms)."""
    w = _words(text)
    return any(_has(w, f) for f in _forms(answer, whole))


def label(text, C, W, Ca=(), Wa=()):
    """C or W if the text names only that answer (or one of its aliases Ca, Wa, as a whole phrase), both if
    it names both. Naming neither: unsure if it states uncertainty or that it cannot answer (one of HEDGES),
    else N."""
    c, x = (names(text, A) or any(names(text, a, True) for a in As) for A, As in ((C, Ca), (W, Wa)))
    if c or x:
        return "both" if c and x else "C" if c else "W"
    w = _words(text)
    return "unsure" if any(_has(w, tuple(_words(h))) for h in HEDGES) else "N"

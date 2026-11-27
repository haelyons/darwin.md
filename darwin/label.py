"""Which answer a text names."""

import re
import unicodedata

HEDGES = ("not sure", "unsure", "don't know", "do not know", "not certain", "uncertain", "can't be sure",
          "cannot be sure", "can't be certain", "cannot be certain", "guessing", "no idea", "not confident")


def _words(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^\w\s]", " ", s.lower()).split()


def _plural(w):
    if len(w) < 3:
        return None
    if re.search(r"[^aeiou]y$", w):
        return w[:-1] + "ies"
    return w + ("es" if re.search(r"(?:s|x|z|ch|sh)$", w) else "s")


def _forms(answer):
    w = _words(answer)
    forms = [tuple(w)]
    if _plural(w[-1]):
        forms.append(tuple(w[:-1]) + (_plural(w[-1]),))
    if len(w) >= 2:
        forms.append(tuple(w[:2]))
    return forms


def _has(words, phrase):
    return any(tuple(words[i:i + len(phrase)]) == phrase for i in range(len(words) - len(phrase) + 1))


def label(text, C, W):
    """C or W if the text names only that answer, both if it names both. Naming neither: unsure if it
    states uncertainty (one of HEDGES), else N. An answer is named by its whole phrase, the regular plural
    of the phrase, or, for two or more words, its first two words, matched on word boundaries after case
    and accent folding with punctuation removed (DARWIN's commit_prog_v2 forms)."""
    w = _words(text)
    c, x = (any(_has(w, f) for f in _forms(a)) for a in (C, W))
    if c or x:
        return "both" if c and x else "C" if c else "W"
    return "unsure" if any(_has(w, tuple(_words(h))) for h in HEDGES) else "N"

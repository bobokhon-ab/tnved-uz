"""Russian text normalization for retrieval and for leak checks.

- normalize(): lowercase, ё -> е, collapse spaces.
- tokenize(): word tokens (Cyrillic, Latin, digits).
- lemma() / stem(): one token -> base form (cached).
- analyze(): the full chain used by BM25: tokens -> stopword filter -> lemma or stem.
"""
from __future__ import annotations

import re
from functools import lru_cache

_TOKEN_RE = re.compile(r"[a-zа-я0-9]+")
_NUM_RE = re.compile(r"^\d+$")
_CYR_RE = re.compile(r"[а-я]")

# Short Russian function-word list (prepositions, conjunctions, particles, pronouns).
# Domain words such as "прочие" stay: they carry meaning in TN VED names.
RU_STOPWORDS = frozenset(
    """
    а без более бы был была были было быть в вам вас весь во вот все всего всех вы где да даже для до его ее ей ему
    если есть еще же за здесь и из или им их к как ко когда кто ли либо мне может мы на над не него нее нет ни них но
    ну о об однако он она они оно от очень по под при с со так также такой там те тем то того тоже той только том ты у
    уже хотя чего чей чем что чтобы эта эти это этот я шт кг г
    """.split()
)
EN_STOPWORDS = frozenset("a an and the of for to in on with by or from at as is are be".split())


def normalize(text: str) -> str:
    """Lowercase, ё -> е, one space between words."""
    t = (text or "").lower().replace("ё", "е")
    return re.sub(r"\s+", " ", t).strip()


def tokenize(text: str) -> list[str]:
    """Word tokens of the normalized text."""
    return _TOKEN_RE.findall(normalize(text))


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3

    return pymorphy3.MorphAnalyzer(lang="ru")


@lru_cache(maxsize=200_000)
def lemma(token: str) -> str:
    """pymorphy3 normal form of a Cyrillic token; other tokens stay as they are."""
    if not _CYR_RE.search(token):
        return token
    return _morph().parse(token)[0].normal_form.replace("ё", "е")


@lru_cache(maxsize=2)
def _stemmer(lang: str):
    import snowballstemmer

    return snowballstemmer.stemmer(lang)


@lru_cache(maxsize=200_000)
def stem(token: str) -> str:
    """Snowball stem: Russian for Cyrillic tokens, English for Latin tokens, digits unchanged."""
    if _NUM_RE.match(token):
        return token
    lang = "russian" if _CYR_RE.search(token) else "english"
    return _stemmer(lang).stemWord(token)


def analyze(
    text: str,
    norm: str = "lemma",
    stopwords: bool = True,
    drop_numbers: bool = True,
    min_len: int = 1,
) -> list[str]:
    """Tokens -> optional filters -> base forms.

    norm: "lemma" (pymorphy3), "stem" (Snowball) or "none".
    drop_numbers: remove tokens that are only digits.
    """
    if norm not in ("lemma", "stem", "none"):
        raise ValueError(f"norm must be lemma, stem or none, not {norm!r}")
    out = []
    for tok in tokenize(text):
        if drop_numbers and _NUM_RE.match(tok):
            continue
        if len(tok) < min_len:
            continue
        if stopwords and (tok in RU_STOPWORDS or tok in EN_STOPWORDS):
            continue
        base = lemma(tok) if norm == "lemma" else stem(tok) if norm == "stem" else tok
        if stopwords and base in RU_STOPWORDS:
            continue
        out.append(base)
    return out

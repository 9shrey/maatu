"""Word error rate for code-mixed speech, where the same word can be written in two scripts.

Reference transcripts of Hindi-English speech write most English words in Latin script
("train"), some in Devanagari ("स्लाइड"); IndicConformer writes all of them in Devanagari
("ट्रेन"). Exact-match WER counts every such word as an error even when it was heard right.
This module reports, side by side:

  wer          exact-match WER after light normalisation (case, punctuation, NFC)
  twer         transliteration-aware WER: two words in *different* scripts also match if
               their phonetic skeleton keys agree (romanise, fold diacritics, normalise
               English spelling, drop vowels, collapse repeats): "train" ~ "ट्रेन" ("trn").
               Words in the same script must still match exactly.
  tcer         character error rate between the romanised reference and hypothesis
  <script>_err / <script>_terr: substitutions + deletions on reference words of that script
               divided by their number (exact / transliteration-aware)

The key is coarse, so an unrelated cross-script pair can match by chance ("car" ~ "कर").
`chance_match_rate` measures that on random unaligned pairs, so the leniency is a number.
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

from .text import DEVANAGARI, KANNADA, LATIN, char_script, normalize_for_wer

# ----------------------------------------------------------------------------- alignment


def align(ref: list, hyp: list, same=None) -> list[tuple[str, int | None, int | None]]:
    """Levenshtein alignment. Returns ops ("eq"|"sub"|"del"|"ins", ref_idx, hyp_idx).
    `same(r, h)` decides whether two tokens match (default: equality)."""
    same = same or (lambda r, h: r == h)
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = d[i], d[i - 1]
        for j in range(1, m + 1):
            row[j] = min(prev[j - 1] + (not same(ri, hyp[j - 1])), prev[j] + 1, row[j - 1] + 1)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (not same(ref[i - 1], hyp[j - 1])):
            ops.append(("eq" if same(ref[i - 1], hyp[j - 1]) else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    return ops[::-1]


def edit_distance(ref: list, hyp: list) -> int:
    return sum(op != "eq" for op, _, _ in align(ref, hyp))


# ----------------------------------------------------------------------------- romanisation

_VIRAMA = {DEVANAGARI: "्", KANNADA: "್"}


def _ends_in_inherent_vowel(word: str) -> bool:
    """True if the last akshara is a bare consonant (no vowel sign, no virama)."""
    if not word:
        return False
    last = word[-1]
    if last in "़":  # nukta: look at the consonant before it
        last = word[-2] if len(word) > 1 else ""
    cat = unicodedata.category(last)
    return cat == "Lo" and not ("ऄ" <= last <= "औ")  # consonant, not an independent vowel


_FOLD = str.maketrans({"ṁ": "n", "ṃ": "n", "ṅ": "n", "ñ": "n", "ṇ": "n", "ṭ": "t", "ḍ": "d",
                       "ś": "s", "ṣ": "s", "ḥ": "h", "ḷ": "l", "ṛ": "r", "ẏ": "y", "ḻ": "l",
                       })


@lru_cache(maxsize=200_000)
def romanize(word: str) -> str:
    """Latin rendering of one word: ISO 15919 for Indic scripts (Hindi word-final schwa
    deleted), diacritics folded to ASCII; Latin words are lower-cased."""
    from indic_transliteration import sanscript

    script = None
    for ch in word:
        s = char_script(ch)
        if s:
            script = s
            break
    if script == DEVANAGARI:
        r = sanscript.transliterate(word, sanscript.DEVANAGARI, sanscript.ISO)
        if _ends_in_inherent_vowel(word) and r.endswith("a"):
            r = r[:-1]
    elif script == KANNADA:
        r = sanscript.transliterate(word, sanscript.KANNADA, sanscript.ISO)
    else:
        r = word
    r = unicodedata.normalize("NFC", r.lower()).replace("m̐", "n").translate(_FOLD)
    r = "".join(c for c in unicodedata.normalize("NFKD", r) if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", r)


_EN_RULES = [  # English spellings -> how they sound, in the romanised-Indic alphabet
    (r"tion", "san"), (r"sion", "san"), (r"ture", "Car"), (r"tch", "C"), (r"ow$", "o"),
    (r"g(?=[eiy])", "j"), (r"ph", "f"), (r"ck", "k"), (r"qu", "kv"), (r"q", "k"),
    (r"x", "ks"), (r"c(?=[eiy])", "s"), (r"ch", "C"), (r"c", "k"), (r"C", "c"),
    (r"th", "t"), (r"sh", "s"), (r"wh", "v"), (r"w", "v"), (r"z", "j"),
    (r"([^aeiou])y$", r"\1i"), (r"e$", ""),
]
_IN_RULES = [  # romanised Indic -> drop aspiration, nukta letters to plain
    (r"kh", "k"), (r"gh", "g"), (r"ch", "c"), (r"jh", "j"), (r"th", "t"), (r"dh", "d"),
    (r"ph", "f"), (r"bh", "b"), (r"z", "j"), (r"n(?=[pbm])", "m"),
]


@lru_cache(maxsize=200_000)
def phonetic_key(word: str) -> str:
    """Coarse skeleton: romanise, normalise spelling, drop vowels (keep a leading one), collapse
    repeated letters. Empty words map to themselves."""
    is_latin = all(char_script(c) in (LATIN, None) for c in word)
    r = romanize(word)
    if not r:
        return word
    rules = _EN_RULES if is_latin else _IN_RULES
    for pat, rep in rules:
        r = re.sub(pat, rep, r)
    head, tail = r[0], re.sub(r"[aeiouy]", "", r[1:])
    key = re.sub(r"(.)\1+", r"\1", head + tail)
    if head in "aeiouy":
        key = "V" + key[1:]
    return key or r


# ----------------------------------------------------------------------------- scoring

def _script_of(word: str) -> str:
    for ch in word:
        s = char_script(ch)
        if s:
            return s
    return "other"


def translit_match(r: str, h: str) -> bool:
    """Same word: identical, or written in different scripts with the same phonetic key.
    Two words in the same script must match exactly, so the key never forgives an
    inflection or spelling error within one script."""
    if r == h:
        return True
    sr, sh = _script_of(r), _script_of(h)
    if sr == sh or "other" in (sr, sh):
        return False
    kr = phonetic_key(r)
    return bool(kr) and kr == phonetic_key(h)


@dataclass
class Score:
    n_utts: int = 0
    ref_words: int = 0
    errors: int = 0            # exact S+D+I
    t_errors: int = 0          # transliteration-aware S+D+I
    ref_chars: int = 0
    t_char_errors: int = 0     # character edits between romanised ref and romanised hyp
    by_script: dict[str, list[int]] = field(default_factory=lambda: defaultdict(lambda: [0, 0, 0]))
    # script -> [n_ref_words, exact S+D on them, transliteration-aware S+D on them]
    _latin_ref: list[tuple[int, str]] = field(default_factory=list)
    _indic_hyp: list[tuple[int, str]] = field(default_factory=list)

    def add(self, ref_text: str, hyp_text: str, chars: bool = True) -> None:
        ref = normalize_for_wer(ref_text).split()
        hyp = normalize_for_wer(hyp_text).split()
        u = self.n_utts
        self.n_utts += 1
        self.ref_words += len(ref)
        ops = align(ref, hyp)
        self.errors += sum(op != "eq" for op, _, _ in ops)
        tops = align(ref, hyp, translit_match)
        self.t_errors += sum(op != "eq" for op, _, _ in tops)
        if chars:  # quadratic in characters: skipped for whole-recording scoring
            rc, hc = list(" ".join(map(romanize, ref))), list(" ".join(map(romanize, hyp)))
            self.ref_chars += len(rc)
            self.t_char_errors += edit_distance(rc, hc)
        for w in ref:
            self.by_script[_script_of(w)][0] += 1
            if _script_of(w) == LATIN:
                self._latin_ref.append((u, w))
        for w in hyp:
            if _script_of(w) in (DEVANAGARI, KANNADA):
                self._indic_hyp.append((u, w))
        for k, oplist in ((1, ops), (2, tops)):
            for op, i, _ in oplist:
                if op in ("sub", "del"):
                    self.by_script[_script_of(ref[i])][k] += 1

    def chance_match_rate(self, n: int = 20000, seed: int = 0) -> float | None:
        """How often the transliteration matcher accepts an *unrelated* pair: a Latin reference
        word and an Indic hypothesis word drawn from different utterances. An estimate of how
        much of the WER-to-TWER gap could be luck rather than recognised words."""
        import random

        if not self._latin_ref or not self._indic_hyp:
            return None
        utts = {u for u, _ in self._latin_ref} | {u for u, _ in self._indic_hyp}
        if len(utts) < 2:
            return None
        rng = random.Random(seed)
        hits = tries = draws = 0
        while tries < n and draws < 20 * n:
            draws += 1
            (ua, a), (ub, b) = rng.choice(self._latin_ref), rng.choice(self._indic_hyp)
            if ua == ub:
                continue
            tries += 1
            hits += translit_match(a, b)
        return hits / tries if tries else None

    def summary(self) -> dict:
        out = {
            "utterances": self.n_utts, "ref_words": self.ref_words,
            "wer": round(self.errors / max(self.ref_words, 1), 4),
            "twer": round(self.t_errors / max(self.ref_words, 1), 4),
        }
        if self.ref_chars:
            out["tcer"] = round(self.t_char_errors / self.ref_chars, 4)
        for script, (n, e, k) in sorted(self.by_script.items()):
            out[f"{script}_words"] = n
            out[f"{script}_err"] = round(e / max(n, 1), 4)
            out[f"{script}_terr"] = round(k / max(n, 1), 4)
        cm = self.chance_match_rate()
        if cm is not None:
            out["chance_match_rate"] = round(cm, 5)
        return out

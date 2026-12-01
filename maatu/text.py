"""Script detection, script-run splitting and incremental sentence segmentation.

Code-mixed Indic text mixes scripts inside one sentence ("ನಾಳೆ meeting ಇದೆ"). TTS voices are
per-language, so the TTS stage needs the text cut into runs of one script; the LLM stage needs
the token stream cut into speakable chunks as early as possible.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

KANNADA = "kn"
DEVANAGARI = "hi"
LATIN = "en"

_RANGES = (
    (0x0C80, 0x0CFF, KANNADA),
    (0x0900, 0x097F, DEVANAGARI),
    (0xA8E0, 0xA8FF, DEVANAGARI),  # Devanagari extended
)


def char_script(ch: str) -> str | None:
    """Script tag of one character, or None for script-neutral characters (digits, punctuation,
    whitespace, symbols), which attach to whatever run they sit in."""
    cp = ord(ch)
    for lo, hi, tag in _RANGES:
        if lo <= cp <= hi:
            return tag
    if ch.isascii() and ch.isalpha():
        return LATIN
    if ch.isalpha() and unicodedata.name(ch, "").startswith("LATIN"):
        return LATIN
    return None


def dominant_script(text: str, default: str = LATIN) -> str:
    counts: dict[str, int] = {}
    for ch in text:
        s = char_script(ch)
        if s:
            counts[s] = counts.get(s, 0) + 1
    if not counts:
        return default
    return max(counts, key=lambda k: counts[k])


def script_runs(text: str, default: str = LATIN) -> list[tuple[str, str]]:
    """Split text into maximal (script, run) pieces. Neutral characters join the current run;
    leading neutral characters join the first scripted run. Whitespace-only runs are dropped.

    >>> script_runs("ನಾಳೆ 10 ಗಂಟೆಗೆ meeting ಇದೆ.")
    [('kn', 'ನಾಳೆ 10 ಗಂಟೆಗೆ'), ('en', 'meeting'), ('kn', 'ಇದೆ.')]
    """
    runs: list[list] = []
    pending = ""  # neutral chars seen before any scripted char
    for ch in text:
        s = char_script(ch)
        if s is None:
            if runs:
                runs[-1][1] += ch
            else:
                pending += ch
            continue
        if runs and runs[-1][0] == s:
            runs[-1][1] += ch
        else:
            if runs:
                # move trailing whitespace of the previous run to the boundary (dropped)
                runs[-1][1] = runs[-1][1].rstrip()
            runs.append([s, pending + ch if not runs else ch])
            pending = ""
    if not runs:
        return [(default, pending.strip())] if pending.strip() else []
    out = [(s, t.strip()) for s, t in runs]
    return [(s, t) for s, t in out if t]


def merge_short_runs(runs: list[tuple[str, str]], matrix: str, max_len: int = 0) -> list[tuple[str, str]]:
    """Fold runs of a non-matrix script that are at most `max_len` characters into the
    neighbouring matrix run (0 disables). Used to avoid voice switches for single letters."""
    if max_len <= 0:
        return runs
    out: list[tuple[str, str]] = []
    for s, t in runs:
        if s != matrix and len(t) <= max_len and out and out[-1][0] == matrix:
            out[-1] = (matrix, out[-1][1] + " " + t)
        elif out and out[-1][0] == s:
            out[-1] = (s, out[-1][1] + " " + t)
        else:
            out.append((s, t))
    return out


# Sentence ends: Latin . ! ? ; Devanagari danda/double danda (also used in Kannada text); newline.
_HARD_END = re.compile(r"([.!?।॥]+[\"')\]]*)(\s+|$)|\n+")
# Clause boundaries that are acceptable cut points for the *first* chunk (latency) only.
_SOFT_END = re.compile(r"([,;:—–]+)(\s+)")
_NUM_DOT = re.compile(r"\d\.$")


@dataclass
class SentenceSegmenter:
    """Incrementally cut an LLM token stream into speakable chunks.

    - Always cut at sentence ends (., !, ?, danda, newline), except a '.' right after a digit
      ("3.5", "1.") which is usually not an end.
    - Before the first chunk has been emitted, also cut at a clause boundary (comma, semicolon)
      once at least `first_min_chars` characters are buffered: the first audio is what the user
      waits for, later chunks only have to keep up with playback.
    - If a chunk still has no boundary after `first_max_words * 2**k` complete words (k = chunks
      already emitted), cut there: a short or unpunctuated reply would otherwise wait for the
      whole LLM answer. The limit doubles because chunk k+1 is generated while chunk k plays:
      the first chunk is what the caller waits for, later ones only have to keep up.
    - Never emit chunks shorter than `min_chars` (merged into the next one) unless flushing.
    """

    first_min_chars: int = 24
    first_max_words: int = 3
    min_chars: int = 2
    eager_first: bool = True
    buf: str = ""
    emitted: int = 0
    _out: list[str] = field(default_factory=list)

    def push(self, delta: str) -> list[str]:
        self.buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            chunk, self.buf = self.buf[:cut].strip(), self.buf[cut:]
            if len(chunk) < self.min_chars:
                self.buf = chunk + " " + self.buf.lstrip()
                break
            out.append(chunk)
            self.emitted += 1
        return out

    def flush(self) -> list[str]:
        chunk, self.buf = self.buf.strip(), ""
        if chunk and any(char_script(c) or c.isdigit() for c in chunk):
            self.emitted += 1
            return [chunk]
        return []

    def _find_cut(self) -> int | None:
        for m in _HARD_END.finditer(self.buf):
            if m.group(1) and m.group(1).startswith(".") and _NUM_DOT.search(self.buf[: m.start(1) + 1]):
                if m.group(2) == "":  # "3." at end of buffer: wait for more text
                    return None
                # "1. " list item or "3.5": treat "N. " as not an end unless followed by newline
                continue
            if m.group(2) == "" and m.group(1):
                # punctuation at the very end of the buffer: could still be "..." or "?!"
                # or a decimal; wait for the next delta to confirm.
                return None
            return m.end()
        if self.eager_first and self.emitted == 0 and len(self.buf) >= self.first_min_chars:
            for m in _SOFT_END.finditer(self.buf):
                if m.start() >= self.first_min_chars // 2:
                    return m.end()
        if self.eager_first and self.first_max_words:
            limit = self.first_max_words * 2 ** min(self.emitted, 6)
            spaces = [m.start() for m in re.finditer(r"\s+", self.buf.lstrip())]
            if len(spaces) >= limit:
                lead = len(self.buf) - len(self.buf.lstrip())
                return lead + spaces[limit - 1]
        return None


_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s'ऀ-ॿಀ-೿]")


def normalize_for_wer(text: str) -> str:
    """Lowercase, strip markdown bold markers and punctuation (keeping Indic combining marks,
    which \\w does not always cover), collapse whitespace."""
    text = unicodedata.normalize("NFC", text.replace("**", ""))
    text = text.lower()
    text = text.replace("।", " ").replace("॥", " ")
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()

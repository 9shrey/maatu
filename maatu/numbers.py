"""Digits to words, per language. MMS-TTS vocabularies have no (or only some) digits, so a
reply like "ಬಸ್ 10:30ಕ್ಕೆ" would otherwise lose its numbers."""
from __future__ import annotations

import re

_HI_0_99 = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस "
    "पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस "
    "सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ "
    "बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर "
    "छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी "
    "नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे"
).split()
assert len(_HI_0_99) == 100


def hindi_int(n: int) -> str:
    """Indian grouping: करोड़ (1e7), लाख (1e5), हज़ार (1e3), सौ (1e2)."""
    if n < 0:
        return "माइनस " + hindi_int(-n)
    if n < 100:
        return _HI_0_99[n]
    parts = []
    for size, word in ((10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        if n >= size:
            parts.append(f"{hindi_int(n // size)} {word}")
            n %= size
    if n:
        parts.append(_HI_0_99[n])
    return " ".join(parts)


def number_words(num: str, lang: str) -> str:
    """Spell one number token ("42", "3.5") in `lang` ('kn', 'hi', 'en')."""
    if "." in num:
        whole, frac = num.split(".", 1)
        point = {"hi": "दशमलव", "kn": "ಬಿಂದು", "en": "point"}[lang]
        digits = " ".join(number_words(d, lang) for d in frac)
        return f"{number_words(whole or '0', lang)} {point} {digits}".strip()
    n = int(num)
    if lang == "hi":
        return hindi_int(n)
    from num2words import num2words

    words = num2words(n, lang="kn" if lang == "kn" else "en")
    return words.replace(",", "").replace("-", " ")


_NUM = re.compile(r"\d+(?:\.\d+)?")


def spell_numbers(text: str, lang: str) -> str:
    """Replace digit runs with words. "10:30" reads as two numbers; separators become spaces.
    Indian digit grouping commas ("1,00,000") are joined first."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"(?<=\d)[:/](?=\d)", " ", text)
    return _NUM.sub(lambda m: f" {number_words(m.group(0), lang)} ", text)

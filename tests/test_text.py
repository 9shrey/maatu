from maatu.numbers import hindi_int, number_words, spell_numbers
from maatu.text import SentenceSegmenter, dominant_script, merge_short_runs, normalize_for_wer, script_runs


def feed(seg, text, step=3):
    out = []
    for i in range(0, len(text), step):
        out += seg.push(text[i:i + step])
    return out + seg.flush()


def test_script_runs_code_mixed_kannada():
    assert script_runs("ನಾಳೆ 10 ಗಂಟೆಗೆ meeting ಇದೆ.") == [
        ("kn", "ನಾಳೆ 10 ಗಂಟೆಗೆ"), ("en", "meeting"), ("kn", "ಇದೆ.")]


def test_script_runs_leading_neutral_and_default():
    assert script_runs("10 बजे train है") == [("hi", "10 बजे"), ("en", "train"), ("hi", "है")]
    assert script_runs("42!", default="kn") == [("kn", "42!")]
    assert script_runs("   ") == []


def test_dominant_script():
    assert dominant_script("ನಾಳೆ meeting ಇದೆ") == "kn"
    assert dominant_script("मेरा phone hang हो रहा है") == "hi"
    assert dominant_script("123", default="hi") == "hi"


def test_merge_short_runs():
    runs = [("hi", "मेरा"), ("en", "a"), ("hi", "है")]
    assert merge_short_runs(runs, "hi", max_len=1) == [("hi", "मेरा a है")]
    assert merge_short_runs(runs, "hi", max_len=0) == runs


def test_segmenter_cuts_at_sentence_ends_including_danda():
    seg = SentenceSegmenter(eager_first=False)
    assert feed(seg, "पहला वाक्य है। दूसरा वाक्य है? English too.") == [
        "पहला वाक्य है।", "दूसरा वाक्य है?", "English too."]


def test_segmenter_does_not_cut_decimals_or_wait_forever():
    seg = SentenceSegmenter(eager_first=False)
    assert seg.push("Version 3.") == []          # might be 3.5: wait
    assert seg.push("5 is out. Next") == ["Version 3.5 is out."]
    assert seg.flush() == ["Next"]


def test_segmenter_eager_first_chunk_at_comma_only_once():
    seg = SentenceSegmenter(first_min_chars=10, first_max_words=0)
    out = feed(seg, "Namaskara friend, the bus leaves at ten, so hurry up.")
    assert out == ["Namaskara friend,", "the bus leaves at ten, so hurry up."]


def test_segmenter_first_chunk_word_fallback():
    seg = SentenceSegmenter(first_max_words=4)
    out = feed(seg, "मार्किंग या स्क्रैचिंग ग्राफिटी को डिफेस करें")
    assert out[0] == "मार्किंग या स्क्रैचिंग ग्राफिटी"
    assert " ".join(out) == "मार्किंग या स्क्रैचिंग ग्राफिटी को डिफेस करें"


def test_segmenter_word_limit_doubles_per_chunk():
    seg = SentenceSegmenter(first_max_words=2, first_min_chars=999)
    words = "a1 b2 c3 d4 e5 f6 g7 h8 i9 j10 k11 l12 m13 n14 o15".split()
    out = feed(seg, " ".join(words) + " ")
    assert [len(c.split()) for c in out] == [2, 4, 8, 1]


def test_segmenter_flush_drops_punctuation_only():
    seg = SentenceSegmenter()
    seg.push("...")
    assert seg.flush() == []


def test_normalize_for_wer():
    assert normalize_for_wer("**Hello**, दुनिया। (test)") == "hello दुनिया test"
    assert normalize_for_wer("carbon-dioxide") == "carbon dioxide"


def test_hindi_numbers():
    assert hindi_int(0) == "शून्य"
    assert hindi_int(21) == "इक्कीस"
    assert hindi_int(100) == "एक सौ"
    assert hindi_int(1234) == "एक हज़ार दो सौ चौंतीस"
    assert hindi_int(250000) == "दो लाख पचास हज़ार"


def test_number_words_other_languages():
    assert number_words("6", "kn") == "ಆರು"
    assert number_words("3.5", "en") == "three point five"


def test_spell_numbers_times_and_grouping():
    assert spell_numbers("6:30 बजे", "hi").split() == ["छह", "तीस", "बजे"]
    assert "लाख" in spell_numbers("1,00,000", "hi")

import pytest

from maatu.metrics import Score, align, phonetic_key, romanize, translit_match


def test_align_counts():
    ops = align("a b c d".split(), "a x c".split())
    kinds = [op for op, _, _ in ops]
    assert kinds.count("eq") == 2 and kinds.count("sub") == 1 and kinds.count("del") == 1


def test_romanize_hindi_schwa_deletion_and_folding():
    assert romanize("ट्रेन") == "tren"
    assert romanize("कार") == "kar"
    assert romanize("ಮೀಟಿಂಗ್") == "miting"
    assert romanize("Phone") == "phone"


@pytest.mark.parametrize("en,native", [
    ("train", "ट्रेन"), ("car", "कार"), ("transportation", "ट्रांसपोर्टेशन"),
    ("marking", "मार्किंग"), ("scratching", "स्क्रैचिंग"), ("oxygen", "ऑक्सीजन"),
    ("impress", "इंप्रेस"), ("window", "विंडो"), ("meeting", "ಮೀಟಿಂಗ್"), ("phone", "फोन"),
])
def test_cross_script_pairs_match(en, native):
    assert phonetic_key(en) == phonetic_key(native)
    assert translit_match(en, native)


def test_same_script_errors_are_never_forgiven():
    # same skeleton key, different words: must not match within one script
    assert phonetic_key("की") == phonetic_key("के")
    assert not translit_match("की", "के")
    assert not translit_match("करता", "करते")


def test_digits_never_match_words():
    assert not translit_match("06", "सिक्स")


def test_score_splits_errors_by_script():
    s = Score()
    s.add("इसने हमें train दी", "इसने हमें ट्रेन दी")
    out = s.summary()
    assert out["wer"] == 0.25          # train vs ट्रेन is an exact-match error
    assert out["twer"] == 0.0          # but the same word across scripts
    assert out["hi_err"] == 0.0 and out["en_err"] == 1.0 and out["en_terr"] == 0.0


def test_score_counts_insertions():
    s = Score()
    s.add("a b", "a b c")
    assert s.summary()["wer"] == 0.5

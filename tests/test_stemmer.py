from pathlib import Path

from modules.stemmer_as import ArifinSetionoStemmer


DICTIONARY = frozenset(
    word.strip().casefold()
    for word in (Path(__file__).parents[1] / "data" / "kamus_dasar.txt")
    .read_text(encoding="utf-8")
    .splitlines()
    if word.strip()
)
STEMMER = ArifinSetionoStemmer(DICTIONARY)
REQUIRED = {
    "makanan": ("makan", ["-an"]),
    "memakan": ("makan", ["mem-"]),
    "dimakan": ("makan", ["di-"]),
    "bukunya": ("buku", ["-nya"]),
    "membeli": ("beli", ["mem-"]),
    "menulis": ("tulis", ["men-"]),
    "menyapu": ("sapu", ["meny-"]),
    "mengambil": ("ambil", ["meng-"]),
    "berjalan": ("jalan", ["ber-"]),
    "pelajaran": ("ajar", ["pel-", "-an"]),
    "pemukul": ("pukul", ["pem-"]),
    "terbang": ("terbang", []),
    "buku-buku": ("buku", ["redup"]),
    "memperbaiki": ("baik", ["mem-", "per-", "-i"]),
    "memukul": ("pukul", ["mem-"]),
    "pemakan": ("makan", ["pem-"]),
    "pemain": ("main", ["pe-"]),
    "mempelajari": ("ajar", ["mem-", "pel-", "-i"]),
    "memasak": ("masak", ["mem-"]),
}


def test_required_words_match_roots_and_rules():
    for word, (expected_root, expected_rules) in REQUIRED.items():
        result = STEMMER.stem(word)
        assert result.root == expected_root, (word, result)
        assert [step.rule for step in result.steps] == expected_rules, (word, result)


def test_dictionary_word_is_not_altered():
    result = STEMMER.stem("terbang")
    assert result.status == "kata dasar"
    assert result.root == "terbang"
    assert result.steps == ()
    assert result.trace_text() == ""


def test_trace_contains_every_before_after_transition():
    result = STEMMER.stem("memperbaiki")
    assert result.trace_text() == "memperbaiki → mem- → perbaiki → per- → baiki → -i → baik"


def test_affixed_reduplication_trace_starts_from_original():
    result = STEMMER.stem("berjalan-jalan")
    assert result.root == "jalan"
    assert result.status == "diubah"
    assert [step.rule for step in result.steps] == ["redup", "ber-"]
    assert result.trace_text() == "berjalan-jalan → redup → berjalan → ber- → jalan"


def test_chained_suffixes():
    assert STEMMER.stem("bukunyalah").root == "buku"
    assert STEMMER.stem("makanannya").root == "makan"


def test_cache_preserves_original_casing():
    stemmer = ArifinSetionoStemmer(DICTIONARY)
    upper = stemmer.stem("Buku-Buku")
    lower = stemmer.stem("buku-buku")
    assert upper.original == "Buku-Buku"
    assert lower.original == "buku-buku"
    assert upper.trace_text() == "Buku-Buku → redup → buku"
    assert lower.trace_text() == "buku-buku → redup → buku"
    assert len(stemmer._cache) == 2  # "buku" and "buku-buku"

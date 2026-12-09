from collections import Counter
from pathlib import Path

from modules.preprocessor import (
    build_corpus,
    case_fold,
    filter_stopwords,
    load_dictionary,
    load_stopwords,
    preprocess,
    run_pipeline,
    tokenize,
)


class Stem:
    def __init__(self, root):
        self.root = root


class FakeStemmer:
    def stem(self, word):
        return Stem(word.rstrip("s"))


def test_word_loaders_normalize_and_filter_invalid_entries(tmp_path):
    words = tmp_path / "words.txt"
    words.write_text(" Ada \nada\naba-ba\noper \"v,\n\n1abc\n", encoding="utf-8")

    assert load_dictionary(words) == frozenset({"ada", "aba-ba"})
    assert load_stopwords(words) == frozenset({"ada", "aba-ba"})


def test_project_dictionary_drops_malformed_line_and_keeps_valid_entries():
    dictionary = load_dictionary(Path("data/kamus_dasar.txt"))
    assert 'oper "v,"' not in dictionary
    assert "makan" in dictionary


def test_case_fold_and_tokenize_keep_only_ascii_hyphenated_words():
    text = "Aba-aba, X 12b https://example.com! café"

    assert case_fold(text) == text.lower()
    assert tokenize(text) == ["aba-aba", "caf"]


def test_filtering_keeps_order_and_repeated_removed_tokens():
    kept, removed = filter_stopwords(
        ["ada", "makan", "ada", "buku"], frozenset({"ada"})
    )

    assert kept == ["makan", "buku"]
    assert removed == ["ada", "ada"]


def test_preprocess_exposes_each_stage_separately():
    result = preprocess("ADA makan-makan dan buku!", frozenset({"dan"}))

    assert result.raw == "ADA makan-makan dan buku!"
    assert result.folded == "ada makan-makan dan buku!"
    assert result.tokens == ["ada", "makan-makan", "dan", "buku"]
    assert result.kept == ["ada", "makan-makan", "buku"]
    assert result.removed == ["dan"]


def test_pipeline_stems_kept_tokens_and_counts_roots():
    result = run_pipeline("books books cats", frozenset(), FakeStemmer())

    assert result.pre.kept == ["books", "books", "cats"]
    assert result.roots == ["book", "book", "cat"]
    assert result.root_counts == Counter({"book": 2, "cat": 1})


def test_build_corpus_skips_unreadable_file(monkeypatch, tmp_path):
    from modules import file_reader

    files = [
        type("File", (), {"path": tmp_path / "bad.txt", "name": "bad.txt"})(),
        type("File", (), {"path": tmp_path / "good.txt", "name": "good.txt"})(),
    ]

    def fake_read_file(path):
        if path.name == "bad.txt":
            return type("Read", (), {"text": "", "error": "unreadable"})()
        return type("Read", (), {"text": "books", "error": None})()

    monkeypatch.setattr(file_reader, "read_file", fake_read_file)
    corpus = build_corpus(files, frozenset(), FakeStemmer())

    assert list(corpus) == ["good.txt"]
    assert corpus["good.txt"].roots == ["book"]

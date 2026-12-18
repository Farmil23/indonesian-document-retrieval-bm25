from pathlib import Path

from modules.algo_viz import reference_bm25, score_summary, trace_stem
from modules.bm25_engine import BM25Index
from modules.preprocessor import load_dictionary
from modules.stemmer_as import ArifinSetionoStemmer

DATA = Path(__file__).resolve().parent.parent / "data"
STEMMER = ArifinSetionoStemmer(load_dictionary(DATA / "kamus_dasar.txt"))


def test_trace_finds_root_in_suffix_stage():
    tr = trace_stem(STEMMER, "memperbaiki")
    assert [s.key for s in tr.stages] == ["prefix1", "prefix2", "suffix"]
    assert tr.stages[-1].hit == "baik" and tr.result.root == "baik"


def test_trace_dictionary_word_has_no_stages():
    assert trace_stem(STEMMER, "terbang").stages == []


def test_reference_bm25_matches_engine():
    docs = {"a": ["x", "x", "y"], "b": ["y", "z"], "c": ["z"]}
    ref = reference_bm25(docs, ["x", "y"], 1.5, 0.75)
    for r in BM25Index(docs).search(["x", "y"]):
        assert abs(ref[r.doc_id] - r.score) < 1e-12


def test_score_summary_grade():
    from modules.algo_viz import Check
    assert score_summary([Check("g", "n", True, "")])[1] == "A"


def test_reflow_joins_lines_and_hyphenation():
    from modules.reader_view import highlight, reflow_text
    assert reflow_text("Pendidikan di Indo-\nnesia sangat\npenting.") == ["Pendidikan di Indonesia sangat penting."]
    assert highlight("AI <b>", ["ai"]) == ("<mark>AI</mark> &lt;b&gt;", 1)

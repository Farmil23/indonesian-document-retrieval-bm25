import math

import pytest

from modules.bm25_engine import BM25Index, OkapiBM25


def test_scores_match_hand_computed_bm25_and_include_details():
    index = BM25Index(
        {
            "a.txt": ["x", "x", "y"],
            "b.txt": ["x", "z"],
            "c.txt": ["z"],
        }
    )

    idf_x = math.log((3 - 2 + 0.5) / (2 + 0.5) + 1)
    expected_a = idf_x * (2 * (1.5 + 1)) / (
        2 + 1.5 * (1 - 0.75 + 0.75 * 3 / 2)
    )
    results = index.search(["x"])

    assert [result.doc_id for result in results] == ["a.txt", "b.txt", "c.txt"]
    assert [result.score for result in results] == pytest.approx(
        [expected_a, idf_x * 2.5 / (1 + 1.5), 0.0]
    )
    result_a = results[0]
    assert result_a.matched_terms == 1
    assert result_a.details[0].term == "x"
    assert result_a.details[0].n_t == 2
    assert result_a.details[0].tf == 2
    assert result_a.details[0].doc_len == 3
    assert result_a.details[0].avgdl == 2
    assert result_a.details[0].contribution == pytest.approx(expected_a)
    assert result_a.score == pytest.approx(
        sum(detail.contribution for detail in result_a.details)
    )


def test_repeated_query_terms_are_counted_per_occurrence():
    index = BM25Index({"a": ["x"], "b": ["y"]})

    once = index.search(["x"])[0]
    twice = index.search(["x", "x"])[0]

    assert twice.score == pytest.approx(2 * once.score)
    assert [detail.term for detail in twice.details] == ["x", "x"]
    assert twice.matched_terms == 1


def test_idf_table_includes_missing_terms_and_preserves_input_order():
    index = BM25Index({"a": ["x"], "b": ["y"]})

    rows = index.idf_table(["unknown", "x"])

    assert [row.term for row in rows] == ["unknown", "x"]
    assert [row.n_t for row in rows] == [0, 1]
    assert rows[0].idf == pytest.approx(math.log(6))
    assert rows[1].idf == pytest.approx(math.log(2))
    assert index.search(["unknown"])[0].score == 0


def test_ties_and_zero_scores_sort_by_document_id():
    index = BM25Index({"z.txt": ["x"], "a.txt": ["x"], "m.txt": ["y"]})

    results = index.search(["x"])

    assert [result.doc_id for result in results] == ["a.txt", "z.txt", "m.txt"]


def test_empty_corpus_and_zero_length_corpus_return_no_results():
    assert BM25Index({}).search(["x"]) == []
    assert BM25Index({"a": [], "b": []}).search(["x"]) == []


def test_term_frequencies_are_safe_to_mutate():
    index = BM25Index({"a": ["x", "x"]})
    frequencies = index.term_frequencies()
    frequencies["a"]["x"] = 0

    assert index.term_frequencies()["a"]["x"] == 2


def test_bm25_parameters_are_validated():
    with pytest.raises(ValueError):
        BM25Index({}, k1=-1)
    with pytest.raises(ValueError):
        BM25Index({}, b=1.1)


def test_legacy_okapi_api_remains_usable():
    index = OkapiBM25().fit({"a": ["x"], "b": ["y"]})

    assert index.skor(["x"])[0].doc_id == "a"
    assert index.idf("x") > 0

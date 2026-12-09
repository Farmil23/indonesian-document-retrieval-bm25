"""Okapi BM25 indexing and scoring."""

import math
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class TermDetail:
    term: str
    n_t: int
    idf: float
    tf: int
    doc_len: int
    avgdl: float
    contribution: float


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    score: float
    matched_terms: int
    details: list[TermDetail]


@dataclass(frozen=True)
class IdfRow:
    term: str
    n_t: int
    idf: float


class BM25Index:
    """An Okapi BM25 index over tokenized documents."""

    def __init__(
        self,
        docs: dict[str, list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self.k1 = k1
        self.b = b
        self._term_frequencies = {
            doc_id: Counter(terms) for doc_id, terms in docs.items()
        }
        self._doc_lengths = {
            doc_id: len(terms) for doc_id, terms in docs.items()
        }
        self.n_docs = len(docs)
        self.avgdl = (
            sum(self._doc_lengths.values()) / self.n_docs if self.n_docs else 0.0
        )
        self._document_frequencies = Counter(
            term
            for frequencies in self._term_frequencies.values()
            for term in frequencies
        )

    def term_frequencies(self) -> dict[str, Counter[str]]:
        """Return each document's root-term frequency counter."""
        return {
            doc_id: frequencies.copy()
            for doc_id, frequencies in self._term_frequencies.items()
        }

    def idf(self, term: str) -> float:
        """Return the non-negative inverse document frequency for a term."""
        n_t = self._document_frequencies[term]
        return math.log((self.n_docs - n_t + 0.5) / (n_t + 0.5) + 1)

    def idf_table(self, terms: list[str]) -> list[IdfRow]:
        """Return IDF and document frequency for each supplied term occurrence."""
        return [
            IdfRow(
                term=term,
                n_t=self._document_frequencies[term],
                idf=self.idf(term),
            )
            for term in terms
        ]

    def search(self, query_terms: list[str]) -> list[SearchResult]:
        """Score and deterministically rank all indexed documents."""
        if not self.n_docs or not self.avgdl:
            return []

        results = []
        for doc_id, frequencies in self._term_frequencies.items():
            doc_len = self._doc_lengths[doc_id]
            details = []
            for term in query_terms:
                tf = frequencies[term]
                term_idf = self.idf(term)
                if tf:
                    denominator = tf + self.k1 * (
                        1 - self.b + self.b * doc_len / self.avgdl
                    )
                    contribution = (
                        term_idf * tf * (self.k1 + 1) / denominator
                    )
                else:
                    contribution = 0.0
                details.append(
                    TermDetail(
                        term=term,
                        n_t=self._document_frequencies[term],
                        idf=term_idf,
                        tf=tf,
                        doc_len=doc_len,
                        avgdl=self.avgdl,
                        contribution=contribution,
                    )
                )

            score = sum(detail.contribution for detail in details)
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    score=score,
                    matched_terms=sum(bool(frequencies[term]) for term in set(query_terms)),
                    details=details,
                )
            )

        return sorted(results, key=lambda result: (-result.score, result.doc_id))


class OkapiBM25(BM25Index):
    """Compatibility adapter for the original fit/score-style API."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._term_frequencies = {}
        self._doc_lengths = {}
        self._document_frequencies = Counter()
        self.n_docs = 0
        self.avgdl = 0.0

    def fit(self, dokumen_token: dict[str, list[str]]) -> "OkapiBM25":
        index = BM25Index(dokumen_token, k1=self.k1, b=self.b)
        self._term_frequencies = index._term_frequencies
        self._doc_lengths = index._doc_lengths
        self._document_frequencies = index._document_frequencies
        self.n_docs = index.n_docs
        self.avgdl = index.avgdl
        return self

    def skor(self, query_token: list[str]) -> list[SearchResult]:
        return self.search(query_token)

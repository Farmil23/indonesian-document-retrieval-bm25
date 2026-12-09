import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[a-z]+(?:-[a-z]+)*")
URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)


class StemResult(Protocol):
    root: str


class Stemmer(Protocol):
    def stem(self, word: str) -> StemResult: ...


@dataclass(frozen=True)
class PreprocessResult:
    raw: str
    folded: str
    tokens: list[str]
    kept: list[str]
    removed: list[str]


@dataclass(frozen=True)
class PipelineResult:
    pre: PreprocessResult
    stems: list[StemResult]
    roots: list[str]
    root_counts: Counter[str]


def _load_word_set(path: Path) -> frozenset[str]:
    with path.open(encoding="utf-8") as file:
        return frozenset(
            token
            for line in file
            if (token := line.strip().lower())
            and TOKEN_PATTERN.fullmatch(token)
        )


def load_dictionary(path: Path) -> frozenset[str]:
    return _load_word_set(path)


def load_stopwords(path: Path) -> frozenset[str]:
    return _load_word_set(path)


def case_fold(text: str) -> str:
    return text.lower()


def tokenize(text: str) -> list[str]:
    text_without_urls = URL_PATTERN.sub(" ", text.lower())
    return [
        token for token in TOKEN_PATTERN.findall(text_without_urls) if len(token) >= 2
    ]


def filter_stopwords(
    tokens: list[str], stopwords: frozenset[str]
) -> tuple[list[str], list[str]]:
    kept = []
    removed = []
    for token in tokens:
        (removed if token in stopwords else kept).append(token)
    return kept, removed


def preprocess(text: str, stopwords: frozenset[str]) -> PreprocessResult:
    folded = case_fold(text)
    tokens = tokenize(folded)
    kept, removed = filter_stopwords(tokens, stopwords)
    return PreprocessResult(text, folded, tokens, kept, removed)


def run_pipeline(
    text: str, stopwords: frozenset[str], stemmer: Stemmer
) -> PipelineResult:
    pre = preprocess(text, stopwords)
    stems = [stemmer.stem(token) for token in pre.kept]
    roots = [result.root for result in stems]
    return PipelineResult(pre, stems, roots, Counter(roots))


def build_corpus(
    files: list[Path], stopwords: frozenset[str], stemmer: Stemmer
) -> dict[str, PipelineResult]:
    from modules.file_reader import load_documents

    corpus = {}
    for path in files:
        try:
            text = load_documents(str(path), path.suffix.lower())
        except Exception as error:
            logger.warning("Could not read %s: %s", path.name, error)
            continue
        corpus[path.name] = run_pipeline(text, stopwords, stemmer)
    return corpus

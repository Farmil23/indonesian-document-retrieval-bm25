from dataclasses import dataclass
from typing import Literal

STAGE_ORDER = ("prefix1", "prefix2", "suffix")
MAX_CANDIDATES = 64


@dataclass(frozen=True)
class StemStep:
    stage: Literal["awalan 1", "awalan 2", "akhiran", "reduplikasi"]
    rule: str
    before: str
    after: str


@dataclass(frozen=True)
class StemResult:
    original: str
    root: str
    status: Literal["kata dasar", "diubah", "tidak ditemukan"]
    steps: tuple[StemStep, ...]

    def trace_text(self):
        if not self.steps:
            return ""
        chain = [self.steps[0].before]
        for step in self.steps:
            chain.extend((step.rule, step.after))
        return " → ".join(chain)


class ArifinSetionoStemmer:
    def __init__(self, dictionary):
        self.dictionary = frozenset(word.casefold() for word in dictionary)

    def stem(self, word):
        original = word
        word = word.casefold()
        if word in self.dictionary:
            return StemResult(original, word, "kata dasar", ())
        if len(word) < 4:
            return StemResult(original, original, "tidak ditemukan", ())
        if "-" in word:
            result = self._stem_hyphenated(original, word)
            if result is not None:
                return result

        candidates = [(word, ())]
        for apply_stage in (self._prefix1, self._prefix2, self._suffix):
            next_candidates, seen = [], set()
            for form, steps in candidates:
                for candidate in (*apply_stage(form, steps), (form, steps)):
                    if candidate[0] not in seen:
                        seen.add(candidate[0])
                        next_candidates.append(candidate)
                    if len(next_candidates) >= MAX_CANDIDATES:
                        break
                if len(next_candidates) >= MAX_CANDIDATES:
                    break
            match = next((item for item in next_candidates if item[0] in self.dictionary and item[1]), None)
            if match:
                return StemResult(original, match[0], "diubah", match[1])
            candidates = next_candidates
        return StemResult(original, original, "tidak ditemukan", ())

    def _candidate(self, before, after, stage, rule, steps):
        if len(after) < 3 or not after[0].isalpha() or after == before:
            return None
        return after, steps + (StemStep(stage, rule, before, after),)

    def _prefix1(self, word, steps):
        rules = (
            ("mem", (("pe", "", False), ("b", "", False), ("f", "", False), ("v", "", False), ("aeiou", "p", True), ("m", "", False))),
            ("meny", (("aeiou", "s", True),)),
            ("meng", (("ghq", "", False), ("aeiou", "", False))),
            ("men", (("cdjz", "", False), ("aeiou", "t", True))),
            ("me", (("lmnrwy", "", False),)),
            ("pem", (("bfv", "", False), ("m", "", False), ("aeiou", "p", True))),
            ("peny", (("aeiou", "s", True),)),
            ("peng", (("ghq", "", False), ("aeiou", "", False))),
            ("pen", (("cdjz", "", False), ("aeiou", "t", True))),
            ("pe", (("", "", False),)),
            ("di", (("", "", False),)),
            ("ke", (("", "", False),)),
            ("se", (("", "", False),)),
            ("te", (("", "", False),)),
            ("be", (("", "", False),)),
        )
        results = []
        for prefix, conditions in rules:
            if not word.startswith(prefix):
                continue
            remainder = word[len(prefix):]
            if prefix == "me" and word.startswith(("mem", "men", "meng", "meny")):
                continue
            if prefix == "pe" and word.startswith(("pem", "pen", "peng", "peny")):
                continue
            if prefix == "mem" and remainder.startswith("pe"):
                candidate = self._candidate(word, remainder, "awalan 1", "mem-", steps)
                if candidate:
                    results.append(candidate)
                continue
            for starts, restore, vowel_only in conditions:
                if prefix in ("mem", "pem") and starts == "aeiou" and remainder.startswith("a"):
                    candidate = self._candidate(word, remainder, "awalan 1", prefix + "-", steps)
                    if candidate:
                        results.append(candidate)
                    continue
                if not remainder or (starts and remainder[0] not in starts):
                    continue
                if vowel_only and remainder[0] not in "aeiou":
                    continue
                candidate = self._candidate(word, restore + remainder, "awalan 1", prefix + "-", steps)
                if candidate and candidate not in results:
                    results.append(candidate)
        return results

    def _prefix2(self, word, steps):
        results = []
        for prefix in ("ber", "per", "ter", "bel", "pel"):
            if word.startswith(prefix):
                candidate = self._candidate(word, word[len(prefix):], "awalan 2", prefix + "-", steps)
                if candidate:
                    results.append(candidate)
        return results

    def _suffix(self, word, steps):
        results = []
        current, current_steps = word, steps
        for suffixes in (("lah", "kah", "pun"), ("ku", "mu", "nya"), ("kan", "an", "i")):
            for suffix in suffixes:
                if current.endswith(suffix):
                    candidate = self._candidate(current, current[:-len(suffix)], "akhiran", "-" + suffix, current_steps)
                    if candidate:
                        current, current_steps = candidate
                        results.append(candidate)
                    break
        return results

    def _stem_hyphenated(self, original, word):
        parts = word.split("-")
        if len(parts) != 2:
            return None
        left, right = parts
        left_result = self.stem(left)
        if left == right:
            if left_result.status == "tidak ditemukan":
                return StemResult(original, original, "tidak ditemukan", ())
            return StemResult(original, left_result.root, "diubah", left_result.steps + (StemStep("reduplikasi", "redup", original, left_result.root),))
        right_result = self.stem(right)
        if left_result.status != "tidak ditemukan" and left_result.root == right_result.root:
            return StemResult(original, left_result.root, "diubah", left_result.steps + (StemStep("reduplikasi", "redup", original, left_result.root),))
        if left_result.status != "tidak ditemukan":
            return StemResult(original, left_result.root, "diubah", left_result.steps + (StemStep("reduplikasi", "redup", original, left_result.root),))
        return StemResult(original, original, "tidak ditemukan", ())


def stem_arifin_setiono(kata, kamus):
    return ArifinSetionoStemmer(kamus).stem(kata)

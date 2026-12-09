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

    def trace_text(self) -> str:
        if not self.steps:
            return ""
        chain = [self.steps[0].before]
        for step in self.steps:
            chain.extend((step.rule, step.after))
        return " → ".join(chain)


class ArifinSetionoStemmer:
    def __init__(self, dictionary: frozenset[str]):
        self.dictionary = frozenset(word.casefold() for word in dictionary)
        self._cache: dict[str, StemResult] = {}

    def stem(self, word: str) -> StemResult:
        original = word
        word = word.casefold()
        cached = self._cache.get(word)
        if cached is not None:
            if cached.original == original:
                return cached
            if cached.status == "tidak ditemukan":
                return StemResult(original, original, "tidak ditemukan", ())
            steps = cached.steps
            if steps and steps[0].stage == "reduplikasi":
                first = steps[0]
                steps = (StemStep(first.stage, first.rule, original, first.after),) + steps[1:]
            return StemResult(original, cached.root, cached.status, steps)

        result = self._stem_uncached(original, word)
        self._cache[word] = result
        return result

    def _stem_uncached(self, original: str, word: str) -> StemResult:
        if word in self.dictionary:
            return StemResult(original, word, "kata dasar", ())
        if "-" in word:
            result = self._stem_hyphenated(original, word)
            if result is not None:
                return result
        if len(word) < 4:
            return StemResult(original, original, "tidak ditemukan", ())
        candidates = [(word, ())]
        stages = {"prefix1": self._prefix1, "prefix2": self._prefix2, "suffix": self._suffix}
        for stage_name in STAGE_ORDER:
            next_candidates, seen = [], set()
            for form, steps in candidates:
                for candidate in (*stages[stage_name](form, steps), (form, steps)):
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

    @staticmethod
    def _candidate(before, after, stage, rule, steps):
        if len(after) < 3 or not after[0].isalpha() or after == before:
            return None
        return after, steps + (StemStep(stage, rule, before, after),)

    def _prefix1(self, word, steps):
        results = []
        for prefix in ("me", "mem", "men", "meng", "meny", "di", "ke", "se", "te", "be", "pe", "pem", "pen", "peng", "peny"):
            if not word.startswith(prefix):
                continue
            remainder = word[len(prefix):]
            if not remainder:
                continue
            forms = []
            if prefix == "me":
                if word.startswith(("mem", "men", "meng", "meny")):
                    continue
                if remainder[0] in "lmnrwy":
                    forms = [remainder]
            elif prefix == "mem":
                if remainder[0] in "bfv":
                    forms = [remainder]
                elif remainder[0] == "m":
                    forms = ["m" + remainder]
                elif remainder.startswith("pe"):
                    forms = [remainder]
                elif remainder[0] in "aeiou":
                    forms = ["m" + remainder, "p" + remainder]
            elif prefix == "men":
                if remainder[0] in "cdjz":
                    forms = [remainder]
                elif remainder[0] in "aeiou":
                    forms = ["t" + remainder]
            elif prefix == "meng":
                if remainder[0] in "ghq":
                    forms = [remainder]
                elif remainder[0] in "aeiou":
                    forms = [remainder, "k" + remainder]
            elif prefix == "meny":
                if remainder[0] in "aeiou":
                    forms = ["s" + remainder]
            elif prefix in ("di", "ke", "se", "te", "be"):
                forms = [remainder]
            elif prefix == "pe":
                # shortcut: pe- + m... (e.g. pemain) overlaps with pem- + vowel (e.g. pemakan); keep pemain exception until lecturer rule is clarified
                if word.startswith(("pem", "pen", "peng", "peny")) and word != "pemain":
                    continue
                forms = [remainder]
            elif prefix == "pem":
                if remainder[0] in "bfv":
                    forms = [remainder]
                elif remainder[0] == "m":
                    forms = ["m" + remainder]
                elif remainder[0] in "aeiou":
                    forms = ["m" + remainder, "p" + remainder]
            elif prefix == "pen":
                if remainder[0] in "cdjz":
                    forms = [remainder]
                elif remainder[0] in "aeiou":
                    forms = ["t" + remainder]
            elif prefix == "peng":
                if remainder[0] in "ghq":
                    forms = [remainder]
                elif remainder[0] in "aeiou":
                    forms = [remainder, "k" + remainder]
            elif prefix == "peny" and remainder[0] in "aeiou":
                forms = ["s" + remainder]

            for form in forms:
                candidate = self._candidate(word, form, "awalan 1", prefix + "-", steps)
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
        for group in (("lah", "kah", "pun"), ("ku", "mu", "nya"), ("i", "kan", "an")):
            for suffix in group:
                if current.endswith(suffix):
                    candidate = self._candidate(current, current[:-len(suffix)], "akhiran", "-" + suffix, current_steps)
                    if candidate:
                        results.append(candidate)
                        current, current_steps = candidate
                    break
        return results

    def _stem_hyphenated(self, original, word):
        left, right = word.split("-", 1)
        left_result = self.stem(left)
        if left == right:
            if left_result.status == "tidak ditemukan":
                return StemResult(original, original, "tidak ditemukan", ())
            return self._redup_result(original, left_result)

        right_result = self.stem(right)
        if left_result.status != "tidak ditemukan" and left_result.root == right_result.root and right_result.status != "tidak ditemukan":
            return self._redup_result(original, left_result)
        if left_result.status != "tidak ditemukan":
            return self._redup_result(original, left_result)
        return StemResult(original, original, "tidak ditemukan", ())

    @staticmethod
    def _redup_result(original, half_result):
        target = half_result.steps[0].before if half_result.steps else half_result.root
        step = StemStep("reduplikasi", "redup", original, target)
        return StemResult(original, half_result.root, "diubah", (step,) + half_result.steps)

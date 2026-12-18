"""Algorithm tracing and self-assessment helpers. Must not import Streamlit."""

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from modules.bm25_engine import BM25Index
from modules.preprocessor import TOKEN_PATTERN, case_fold, filter_stopwords, tokenize
from modules.stemmer_as import MAX_CANDIDATES, STAGE_ORDER, ArifinSetionoStemmer, StemResult

STAGE_LABEL = {
    "prefix1": "Awalan 1 · me-, di-, ke-, se-, te-, be-, pe- (+ peluluhan)",
    "prefix2": "Awalan 2 · ber-, per-, ter-, bel-, pel-",
    "suffix": "Akhiran · -lah, -kah, -pun, -ku, -mu, -nya, -i, -kan, -an",
}


# ----------------------------------------------------------------- stemmer trace
@dataclass(frozen=True)
class Cand:
    form: str
    rule: str  # rule that produced it, or "tanpa perubahan"
    parent: str
    in_dict: bool


@dataclass
class StageTrace:
    key: str
    label: str
    cands: list[Cand] = field(default_factory=list)
    hit: str | None = None
    skipped: bool = False


@dataclass
class StemTrace:
    word: str
    in_dict: bool
    too_short: bool
    hyphen: bool
    stages: list[StageTrace]
    result: StemResult
    halves: tuple[StemResult, StemResult] | None = None


def trace_stem(stemmer: ArifinSetionoStemmer, word: str) -> StemTrace:
    """Replay the stemmer stage by stage, keeping every candidate (mirrors _stem_uncached)."""
    w = word.strip().casefold()
    dic = stemmer.dictionary
    result = stemmer.stem(w)
    tr = StemTrace(w, w in dic, len(w) < 4 and "-" not in w, "-" in w and w not in dic, [], result)
    if tr.hyphen:
        left, right = w.split("-", 1)
        tr.halves = (stemmer.stem(left), stemmer.stem(right))
    if tr.in_dict or tr.hyphen or tr.too_short:
        return tr
    fns = {"prefix1": stemmer._prefix1, "prefix2": stemmer._prefix2, "suffix": stemmer._suffix}
    candidates: list = [(w, ())]
    done = False
    for key in STAGE_ORDER:
        st = StageTrace(key, STAGE_LABEL[key])
        if done:
            st.skipped = True
            tr.stages.append(st)
            continue
        nxt, seen = [], set()
        for form, steps in candidates:
            for cand in (*fns[key](form, steps), (form, steps)):
                if cand[0] not in seen:
                    seen.add(cand[0])
                    rule = "tanpa perubahan" if cand[1] is steps or cand[1] == steps else cand[1][-1].rule
                    nxt.append(cand)
                    st.cands.append(Cand(cand[0], rule, form, cand[0] in dic))
                if len(nxt) >= MAX_CANDIDATES:
                    break
            if len(nxt) >= MAX_CANDIDATES:
                break
        match = next((c for c in nxt if c[0] in dic and c[1]), None)
        if match:
            st.hit, done = match[0], True
        candidates = nxt
        tr.stages.append(st)
    return tr


# ------------------------------------------------------------- BM25 reference
def reference_bm25(docs: dict[str, list[str]], query: list[str], k1: float, b: float) -> dict[str, float]:
    """Independent from-scratch BM25 used only to cross-check BM25Index."""
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs.values()) / n_docs
    out = {}
    for doc_id, toks in docs.items():
        total = 0.0
        for t in query:
            n = sum(1 for d in docs.values() if t in d)
            idf = math.log(1 + (n_docs - n + 0.5) / (n + 0.5))
            f = toks.count(t)
            total += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(toks) / avgdl))
        out[doc_id] = total
    return out


# ----------------------------------------------------------- self assessment
@dataclass(frozen=True)
class Check:
    group: str
    name: str
    ok: bool
    detail: str
    req: str = ""
    weight: int = 1


STEM_CASES = [
    ("makanan", "makan", ["-an"]), ("memakan", "makan", ["mem-"]), ("dimakan", "makan", ["di-"]),
    ("bukunya", "buku", ["-nya"]), ("membeli", "beli", ["mem-"]), ("menulis", "tulis", ["men-"]),
    ("menyapu", "sapu", ["meny-"]), ("mengambil", "ambil", ["meng-"]), ("berjalan", "jalan", ["ber-"]),
    ("pelajaran", "ajar", ["pel-", "-an"]), ("pemukul", "pukul", ["pem-"]), ("terbang", "terbang", []),
    ("buku-buku", "buku", ["redup"]), ("memperbaiki", "baik", ["mem-", "per-", "-i"]),
    ("memukul", "pukul", ["mem-"]), ("pemakan", "makan", ["pem-"]), ("pemain", "main", ["pe-"]),
    ("mempelajari", "ajar", ["mem-", "pel-", "-i"]), ("memasak", "masak", ["mem-"]),
]


def run_self_tests(stemmer, stopwords, files, read_results, corpus, k1=1.5, b=0.75) -> list[Check]:
    checks: list[Check] = []
    add = lambda *a, **k: checks.append(Check(*a, **k))  # noqa: E731
    G1, G2, G3, G4, G5 = "Stemmer Arifin–Setiono", "Preprocessing", "Okapi BM25", "Dokumen & korpus", "Integritas"

    for word, root, rules in STEM_CASES:
        r = stemmer.stem(word)
        got = [s.rule for s in r.steps]
        add(G1, f"{word} → {root}", r.root == root and got == rules,
            f"hasil {r.root} · aturan {got or '—'} · harapan {root} · {rules or '—'}", "R1,R8")

    # preprocessing
    sample = "Kunjungi HTTPS://contoh.com/Abc, Buku123 Baru!"
    add(G2, "Case folding → huruf kecil semua", case_fold(sample) == sample.lower(), case_fold(sample), "R6")
    add(G2, "Tokenizing buang URL, angka, tanda baca", tokenize(sample) == ["kunjungi", "buku", "baru"],
        str(tokenize(sample)), "R6")
    add(G2, "Kata berstrip tetap satu token", tokenize("abal-abal") == ["abal-abal"], str(tokenize("abal-abal")), "R6")
    tk = [t for r in corpus.values() for t in r.pre.tokens]
    add(G2, "Semua token korpus sesuai pola & ≥ 2 huruf",
        all(TOKEN_PATTERN.fullmatch(t) and len(t) >= 2 for t in tk), f"{len(tk):,} token diperiksa", "R6")
    ok_part = all(
        Counter(r.pre.kept) + Counter(r.pre.removed) == Counter(r.pre.tokens)
        and not any(t in stopwords for t in r.pre.kept) and all(t in stopwords for t in r.pre.removed)
        for r in corpus.values())
    add(G2, "Filtering: kept + removed = token, tanpa stopword tersisa", ok_part, f"{len(corpus)} dokumen", "R6")
    k, rm = filter_stopwords(["yang", "buku", "dan"], stopwords)
    add(G2, "Stopword 'yang', 'dan' terbuang", k == ["buku"] and rm == ["yang", "dan"], f"kept={k} removed={rm}", "R6")
    add(G2, "Jumlah hasil stemming = jumlah token terfilter",
        all(len(r.stems) == len(r.pre.kept) for r in corpus.values()), "urutan folding→token→filter→stem", "R6")

    # integrity of stemmer on real corpus
    uniq = {t for r in corpus.values() for t in r.pre.kept}
    res = {t: stemmer.stem(t) for t in uniq}
    changed_dict = [t for t in uniq if t in stemmer.dictionary and res[t].root != t]
    add(G5, "Kata yang sudah ada di kamus tidak pernah diubah", not changed_dict,
        f"{len(uniq):,} kata unik diperiksa; pelanggaran: {changed_dict[:3] or 0}", "R1")
    bad = [t for t, x in res.items() if x.status == "diubah" and x.root not in stemmer.dictionary]
    add(G5, "Semua hasil 'diubah' adalah kata dasar di kamus", not bad, f"pelanggaran: {bad[:3] or 0}", "R1,R8")
    add(G5, "Kata 'tidak ditemukan' dikembalikan apa adanya",
        all(x.root == t for t, x in res.items() if x.status == "tidak ditemukan"), "akar = kata asli", "R8")
    add(G5, "Stemmer deterministik (dua kali jalan sama)",
        all(stemmer.stem(t).root == res[t].root for t in list(uniq)[:300]), "300 sampel", "R1")

    # BM25
    toy = {"d1": ["a", "a"], "d2": ["b"]}
    s = BM25Index(toy).search(["a"])[0]
    add(G3, "Hitungan manual: IDF=ln2, skor d1 = 0,8944",
        abs(s.details[0].idf - math.log(2)) < 1e-9 and abs(s.score - 0.894383) < 1e-5,
        f"IDF={s.details[0].idf:.6f}, skor={s.score:.6f}", "R2,R9", 2)
    long_short = {"x": ["a", "z"], "y": ["a"] + ["z"] * 9}
    sc = {r.doc_id: r.score for r in BM25Index(long_short, b=0.0).search(["a"])}
    add(G3, "b = 0 → panjang dokumen tak berpengaruh", abs(sc["x"] - sc["y"]) < 1e-12, f"{sc['x']:.6f} = {sc['y']:.6f}", "R2")
    if corpus:
        docs = {n: r.roots for n, r in corpus.items()}
        idx = BM25Index(docs, k1, b)
        top = [t for t, _ in Counter(t for r in docs.values() for t in r).most_common(3)]
        queries = [top[:1], top[:2], top[1:3] + ["zzzxyz"]]
        worst, sorted_ok, sum_ok = 0.0, True, True
        for q in queries:
            if not q:
                continue
            ref, got = reference_bm25(docs, q, k1, b), idx.search(q)
            worst = max(worst, max(abs(ref[r.doc_id] - r.score) for r in got))
            sorted_ok &= all(got[i].score >= got[i + 1].score for i in range(len(got) - 1))
            sum_ok &= all(abs(sum(d.contribution for d in r.details) - r.score) < 1e-12 for r in got)
        add(G3, "Skor cocok dengan implementasi pembanding independen", worst < 1e-9,
            f"selisih maks {worst:.2e} pada {len(queries)} kueri nyata", "R2,R9", 3)
        add(G3, "Ranking urut skor tertinggi → terendah", sorted_ok, "semua kueri uji", "R2")
        add(G3, "Σ kontribusi per term = skor dokumen", sum_ok, "toleransi 1e-12", "R9")
        add(G3, "IDF tidak pernah negatif", all(idx.idf(t) >= 0 for r in docs.values() for t in set(r)),
            "rumus ln((N−n+0,5)/(n+0,5)+1)", "R9")
        add(G3, "Term di luar korpus berkontribusi 0",
            all(d.contribution == 0 for r in idx.search(["zzzxyz"]) for d in r.details), "'zzzxyz'", "R9")
        add(G3, "Pencarian deterministik", [(r.doc_id, r.score) for r in idx.search(top[:2])]
            == [(r.doc_id, r.score) for r in idx.search(top[:2])], "dua kali jalan sama", "R2")

    # documents
    errs = [n for n, x in read_results.items() if x.error]
    exts = sorted({f.ext for f in files})
    add(G4, "Folder terdaftar & file terdeteksi", bool(files), f"{len(files)} file · tipe {', '.join(exts) or '—'}", "R5")
    add(G4, "Semua file terbaca tanpa error", not errs and bool(files), f"gagal: {errs or 0}", "R3,R4")
    add(G4, "Kata dasar + jumlah konsisten (Σ frekuensi = jumlah token)",
        all(sum(r.root_counts.values()) == len(r.pre.kept) for r in corpus.values()) and bool(corpus),
        "per dokumen", "R7")
    add(G4, "Corong data menyusut: karakter ≥ token ≥ terfilter ≥ akar unik",
        all(len(r.pre.raw) >= len(r.pre.tokens) >= len(r.pre.kept) >= len(r.root_counts) for r in corpus.values())
        and bool(corpus), "setiap dokumen", "R6,R7")
    return checks


def score_summary(checks: list[Check]) -> tuple[float, str]:
    total = sum(c.weight for c in checks) or 1
    pct = 100 * sum(c.weight for c in checks if c.ok) / total
    grade = "A" if pct >= 90 else "B" if pct >= 80 else "C" if pct >= 65 else "D" if pct >= 50 else "E"
    return pct, grade

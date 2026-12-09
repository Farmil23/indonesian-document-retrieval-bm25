# PRD: Indonesian Document Retrieval (Temu Balik Dokumen)

**Version:** 2.1 (adapted to the existing repository structure; owner-specified module flows added in sections 6 and 8.1)
**Stemming:** Arifin–Setiono (dictionary-based) **Ranking:** Okapi BM25
**Stack:** Python ≥ 3.10, Streamlit, managed with `uv` **OS:** Windows (paths like `D:\Kuliah\...`) **UI language:** Indonesian **Doc language:** English
**Companion file:** `context/DESIGN_SYSTEMS.md` (visual rules, theme, components). Read it before writing any UI code. Do not copy its CSS into the PRD or create `assets/theme.css` unless implementing the app; treat it as a specification.

---

## 0. Instructions for the coding agent

1. **The repository already exists and some modules already contain code.** Before implementing a broad feature or replacing modules, inspect the touched code and report a concise audit. For focused changes, audit the relevant files rather than repeating the full-repository audit. Do not delete or blindly overwrite existing files.
2. Read this file, then `context/DESIGN_SYSTEMS.md`, then build in the order in section 12.
3. Keep the existing file and module names (section 8). Add only the new files listed there.
4. Do not add runtime dependencies beyond those in `requirements.txt`. Implement BM25 and the stemmer yourself. `pytest` may be added as a **dev** dependency.
5. The four NLP modules (`file_reader`, `preprocessor`, `stemmer_as`, `bm25_engine`) must not import Streamlit, so they can be unit-tested.
6. Every user-facing string is Indonesian. Code, identifiers, comments and docstrings are English. Keep explanations to the user concise; report important risks and validation gaps, not generic skipped-work boilerplate.
7. When something is marked **[DECISION]**, use the stated default and leave a `# DECISION:` comment.
8. This project is primarily developed on Windows. Use `pathlib.Path` for filesystem paths and always pass `encoding=` when opening text files. Platform-specific paths are allowed only when required by an explicitly Windows-specific integration; isolate them and provide a clear fallback where practical.

---

## 1. Goal

A Streamlit app that lets a student load Indonesian text documents (PDF, DOC/DOCX, TXT), run the full text preprocessing pipeline, and rank documents against a free-text query using Okapi BM25. The app must make every intermediate step visible, because it is graded on whether each step can be shown.

### Non-goals

- No database, user accounts, or authentication.
- No semantic or embedding search, and no query expansion.
- No OCR for scanned PDFs (show a clear message instead).
- No cloud deployment work.

---

## 2. Source requirements and traceability

Taken from the original assignment. Each row maps to a feature in section 5.

| ID | Requirement (from assignment) | Feature |
|----|-------------------------------|---------|
| R1 | Stemming algorithm is **Setiono** (Arifin–Setiono) | F-30 to F-37 |
| R2 | Retrieval method is **Okapi BM25** | F-50 to F-57 |
| R3 | Indonesian text; read **pdf, doc, txt** | F-02, F-03 |
| R4 | Read one specific document file | F-03, F-04 |
| R5 | List files in a directory/folder | F-01 |
| R6 | Preprocessing: case folding, tokenizing, filtering, stemming | F-10 to F-14 |
| R7 | Show root words and **count of root words** per document | F-40 to F-42 |
| R8 | Show the stemming results | F-35, F-36 |
| R9 | Show query-to-document similarity calculation | F-50 to F-57 |

---

## 3. Current repository state

This section describes the repository when this context was last audited. Treat it as a snapshot, not an enduring fact; inspect the current files before each implementation task.

### 3.1 Current tree

```
indonesian-document-retrieval-bm25/
│   .gitignore
│   app.py
│   pyproject.toml
│   README.md
│   requirements.txt
│   uv.lock
├───data
│   │   kamus_dasar.txt
│   │   stopwords.txt
│   └───dokumen_uji/      (only .gitkeep)
├───context/              (AGENTS.md, PRD.md, DESIGN_SYSTEMS.md)
└───modules
        __init__.py
        bm25_engine.py
        file_reader.py
        preprocessor.py
        stemmer_as.py
```

### 3.2 Gap analysis and mandatory audit

The table below records a snapshot of the existing `.py` files at the last audit. Re-open the relevant files before implementation because repository state may have changed.

| Existing file | Target responsibility | Audit action |
|---------------|-----------------------|--------------|
| `app.py` | Thin Streamlit shell: page config, theme injection, sidebar, tab dispatch | Current file has a 3-tab shell with placeholder bodies. Replace/refactor only after auditing the modules and required behaviors. |
| `modules/file_reader.py` | CLI document loading and term-count reporting | Keep the existing prototype contract: `load_stopwords()` loads the configured stopword file; `load_documents(file_path, ext)` extracts PDF, TXT, or DOCX text with LangChain loaders; `preprocessing_and_count(text)` lowercases, filters non-ASCII letters, removes stopwords, stems with Sastrawi, and returns a `Counter`; `process_directory(folder_path=FOLDER_DOKUMEN)` prints per-file term counts. It imports Sastrawi at module load, which is not declared in the project dependencies. Do not assume the target UI API (`FileInfo`, `ReadResult`, `list_files`, `read_file`) exists. |
| `modules/preprocessor.py` | Dictionary and stopword loading, case folding, tokenizing, filtering, the `preprocess` pipeline | Current file contains placeholder functions only. Implement and test the target contract. |
| `modules/stemmer_as.py` | `ArifinSetionoStemmer` (sections 6 and 8.1) | Current file contains a placeholder function with a different name/signature. Implement the target contract and tests, preserving any externally required output format if identified. |
| `modules/bm25_engine.py` | `BM25Index` (section 7) | Current file contains a placeholder `OkapiBM25` class with unfinished methods and a different API. Implement the target contract and tests. |
| `data/dokumen_uji/` | Default corpus folder | Contains only `.gitkeep` at the time this context was written. Add sample documents (section 12, step 2). |
| `context/` | Agent context and design documentation | These files live here as `PRD.md`, `DESIGN_SYSTEMS.md`, and `AGENTS.md`. Keep references aligned with these paths unless the files are deliberately moved. |

**Report the audit as a short table** (file → keep / fix / rewrite, with one line of reasoning) before changing code. Preserve an existing module's current contract unless a requirement explicitly needs a different API; when migrating a contract, update callers, dependencies, and tests together.

### 3.3 Data files

| File | Role | Notes the agent must handle |
|------|------|-----------------------------|
| `data/kamus_dasar.txt` | Root-word dictionary used by the stemmer | 29,932 line-separated entries in the current file; lowercase. Contains hyphenated entries and exactly one malformed line (`oper "v,"` near line 19362). **Normalize on load:** strip whitespace, lowercase, drop any line that does not match `^[a-z]+(-[a-z]+)*$`, and deduplicate. Store as a `frozenset[str]`. Treat entry counts and line endings as a snapshot; derive test expectations from the normalized loaded data. |
| `data/stopwords.txt` | Stopword list for filtering | 758 non-empty entries in the current file. Normalize with strip/lowercase and the same token regex; ignore blank lines and deduplicate when loading. Contains hyphenated entries (e.g. `bermacam-macam`). Treat counts as a snapshot; derive tests from the normalized loaded data. Tokenization permits only ASCII letters and internal hyphens, so tokens containing accented characters are split or discarded by design; confirm this matches the assignment's language-data expectations. |

Both files are already in the right place. Open them with `encoding="utf-8"`.

### 3.4 Dependency findings (important)

- **`indonlp==0.2.0` contains no stemmer.** It only offers `remove_html`, `remove_url`, `remove_stopwords`, `replace_slang`, `replace_word_elongation` and emoji helpers. The Arifin–Setiono stemmer **must be implemented from scratch** in `modules/stemmer_as.py` using `data/kamus_dasar.txt`. **[DECISION]** Do not use `indoNLP` at all, so the filtering stage is fully traceable against `data/stopwords.txt`. If existing code imports it, remove those imports.
- **No BM25 library is listed.** Implement Okapi BM25 manually in `modules/bm25_engine.py`. This is also required so the calculation can be displayed (R9).
- `modules/file_reader.py` currently uses `langchain-community` loaders (`PyMuPDFLoader`, `TextLoader`, `Docx2txtLoader`) for PDF, TXT, and DOCX, and imports `Sastrawi` for stemming in `preprocessing_and_count`. `langchain-community` and Sastrawi integration are part of the existing prototype; do not silently replace them when changing its behavior. The project manifest currently does not declare Sastrawi, so importing this module can fail in a clean environment. Legacy `.doc` is not supported by the current reader.
- `pyproject.toml` currently sets `[tool.uv] package = false`. Keep that. Because `modules` is a plain folder, run everything from the project root so `from modules.xxx import ...` resolves. For tests, add to `pyproject.toml`:
  ```toml
  [tool.pytest.ini_options]
  pythonpath = ["."]
  testpaths = ["tests"]
  ```
- Run the app with `uv run streamlit run app.py`. Update `README.md` with this command and the folder layout.

---

## 4. Users

A university student and their lecturer. The student runs the app locally to demonstrate each pipeline stage. The lecturer reads the output to verify the algorithms were applied correctly. Neither needs login or setup beyond `uv run streamlit run app.py`.

---

## 5. Functional requirements

Priority: **M** = must, **S** = should.

### 5.1 Tab 1 — Dokumen (`daftar file + isi mentah`)

**App.py Goal:** semua output wajib tampil di layar. Tab 1 menampilkan daftar file di folder dan isi mentah dokumen yang dipilih.

| ID | Pri | Requirement |
|----|-----|-------------|
| F-01 | M | Sidebar text input for a **folder path** (default `data/dokumen_uji`). List supported files (`.pdf`, `.doc`, `.docx`, `.txt`, case-insensitive extension) in a table: file name, type, size (KB), number of characters once read. Non-recursive. Accept relative paths (resolved from the project root) and absolute paths supported by the host OS; the app is primarily tested on Windows. Do not assume a Windows drive path is valid on other OSes. Show an empty state if the folder is missing or has no supported files. |
| F-02 | M | Detect file type by extension. Route to the matching reader in `modules/file_reader.py`. |
| F-03 | M | Select **one** file from the listed files and display its extracted raw text (scrollable, read-only) directly on screen. |
| F-04 | M | Show extraction stats for that file: characters, words (whitespace split), pages (PDF only). |
| F-05 | S | Upload widget that saves uploaded files into the chosen folder, then refreshes the list. |

### 5.2 Tab 2 — Preprocessing & Stemming (`case folding, token, filtering, tabel stemming sebelum vs sesudah, tabel kata dasar + jumlah`)

Operates on the file selected in F-03. All outputs must be visibly rendered on screen in this tab, in order:

| ID | Pri | Stage | Rule |
|----|-----|-------|------|
| F-10 | M | **Case folding** | `text.lower()`. Show before/after for the first 500 characters. |
| F-11 | M | **Tokenizing** | Remove URLs and digits/punctuation, then extract tokens with regex `[a-z]+(?:-[a-z]+)*`. Keep hyphenated words as one token (`abal-abal`). Drop tokens shorter than 2 characters. Show token list and token count. |
| F-12 | M | **Filtering** | Remove tokens found in the normalized stopword set. Show kept tokens, removed tokens (with how many times each), and both counts. |
| F-13 | M | **Stemming** | Apply the stemmer (section 6) to each kept token. Show the resulting list and count. Stemming is a separate step after the three preprocessing functions (section 8.1). |
| F-14 | S | A summary strip showing the funnel: raw characters, tokens, after filtering, unique root words. |

Pipeline order is fixed: **case folding → tokenizing → filtering → stemming**. The same function is used for documents and queries (section 7.2).

**Stemming table & tester (inside Tab 2):**

| ID | Pri | Requirement |
|----|-----|-------------|
| F-30 | M | Implement the stemmer exactly as specified in section 6. |
| F-31 | M | Cache stemming per unique word (`dict` or `functools.lru_cache`) so each distinct word is stemmed once per session. |
| F-35 | M | Table of **unique** filtered words for the selected document (**tabel stemming sebelum vs sesudah**): original word, root word, status, frequency. |
| F-36 | M | Each row also shows the **trace of the word before vs after stemming**, one entry per step with the form before and after it, e.g. `memperbaiki → mem- → perbaiki → per- → baiki → -i → baik` (format defined in section 6.6). Provide a filter: all / changed only / unresolved only. |
| F-37 | S | A one-word tester: type a word, see its stemming trace step by step. |

Status values: `kata dasar` (already in the dictionary), `diubah` (stemmed to a dictionary word), `tidak ditemukan` (no dictionary match; original word kept).

**Root words & counts (inside Tab 2 — `tabel kata dasar + jumlah`):**

| ID | Pri | Requirement |
|----|-----|-------------|
| F-40 | M | For the selected document, table: root word, frequency (count of occurrences), sorted by frequency descending. Include resolved words and unresolved ones, flagged. |
| F-41 | M | Metrics: **total root-word tokens**, **unique root words**, unresolved count. |
| F-42 | M | A summary table across **all** documents in the folder: file name, total tokens after filtering, unique root words, total root-word tokens. |
| F-43 | S | Bar chart of the top 15 root words. |
| F-44 | S | Download CSV for tables in F-35 and F-40. |

### 5.3 Tab 3 — Pencarian BM25 (`hasil query + tabel ranking`)

| ID | Pri | Requirement |
|----|-----|-------------|
| F-50 | M | Query text box and a "Cari" button. |
| F-51 | M | Run the query through the same pipeline (section 7.2). Show the query's processed terms on screen. |
| F-52 | M | Build the index over **all** supported documents in the folder (cached; rebuilt when the folder or file set changes). |
| F-53 | M | Ranked result table displayed on screen with columns: **Peringkat**, **Nama File**, **Skor BM25**, **Cuplikan** (plus matched term count / proportional score bar). Documents with score 0 appear below the ranked list, marked "Tidak cocok". |
| F-54 | M | Each result row can be expanded to show the **calculation detail**: for every query term, the values `n(t)`, `IDF`, `f(t,d)`, `|d|`, `avgdl`, and the term's score contribution; plus the sum. |
| F-55 | M | Show global statistics used: `N`, `avgdl`, `k1`, `b`. |
| F-56 | S | Sidebar controls for `k1` (default **1.5**) and `b` (default **0.75**), clearly labelled as advanced. Show a horizontal score bar per result relative to the top score. |
| F-57 | M | Under the ranking, show (a) the **root-word frequency per document** for each query term as a matrix (rows: query terms, columns: documents) and (b) a table of the **IDF value** of each query term with its `n(t)`. Results are always sorted by BM25 score, highest first. |

---

## 6. Arifin–Setiono stemmer specification

**Goal:** implement the assignment's Arifin–Setiono variant in `modules/stemmer_as.py`, class `ArifinSetionoStemmer` taking the dictionary set. The specific rules below are project/lecturer requirements and should not be assumed to define every published variant.

**Flow (specified by the owner):**

```
1. Cek kamus           →  is the word already a dictionary word?
2. Awalan 1            →  me-, di-, ke-, se-, te-, be-, pe-   (with peluluhan / recoding)
3. Awalan 2            →  ber-, per-, ter-, bel-, pel-
4. Akhiran             →  -lah, -kah, -pun, -ku, -mu, -nya, -i, -kan, -an
```

This is the assignment-specific rule set for this project, not a claim that it exhaustively describes every published Arifin–Setiono variant. The open questions in section 13 remain until checked against the lecturer's reference.

**Output:** a trace of the word **before vs after** stemming: for every step, which rule fired and the form before and after it (section 6.6).

The stemmer is **dictionary-validated**: a stem is accepted only if it is in `data/kamus_dasar.txt`. The stage order above is a single ordered constant (`STAGE_ORDER = ("prefix1", "prefix2", "suffix")`) so it can be changed in one place.

### 6.1 Algorithm

Stages run in the order above. Because a stage can strip something that turns out to be wrong, the stemmer keeps a **list of candidates** instead of one string. Each candidate is `(form, steps_so_far)`.

```
stem(word):
  1. If word in dictionary                  -> StemResult(word, word, "kata dasar", ())
  2. If len(word) < 4                       -> StemResult(word, word, "tidak ditemukan", ())
  3. candidates = [(word, ())]
  4. For each stage in (prefix1, prefix2, suffix):
       for each candidate in candidates (in list order):
           add every candidate produced by that stage's rules (tables 6.2 to 6.4),
           keeping the unstripped candidate too, so a stage can be skipped
       if any new candidate (first in list order) is in the dictionary:
           return StemResult(word, that candidate's form, "diubah", its steps)
  5. Nothing matched                        -> StemResult(word, word, "tidak ditemukan", ())
```

Rules:

- **Dictionary check comes first and wins.** A word that is already in the dictionary is never altered.
- **Earlier stage wins.** The check runs after each stage, so a hit from `prefix1` is returned before `prefix2` or `suffix` run. Within a stage, the first hit in list order wins; the candidate order for stage "awalan 1" is given in section 6.2.
- A stripped form must be at least **3 letters** long and start with a letter.
- Dead-end candidates (not in the dictionary) are **kept** and passed to the next stage. This is what lets `memperbaiki` become `perbaiki` (prefix 1), `baiki` (prefix 2) and then `baik` (suffix).
- Cap the candidate list at 64 entries to bound the work.
- If nothing matches, return the **original word** with status `tidak ditemukan`.

### 6.2 Stage "awalan 1": me-, di-, ke-, se-, te-, be-, pe-, with peluluhan

W is the remainder after removing the prefix. Each rule only applies when W starts with the letters in the "W starts with" column. These **phonological conditions are required**: without them the stemmer over-strips (for example `memakan` would become `akan` through `mem-` + `akan`, because `akan` is a dictionary word).

| Prefix | W starts with | Candidate stem | Examples |
|--------|---------------|----------------|----------|
| `me-` | l, m, n, r, w, y | W | `melihat`→`lihat` |
| `mem-` | b, f, v | W | `membeli`→`beli` |
| `mem-` | m | W | `memakan`→`makan` |
| `mem-` | vowel | `p`+W (peluluhan) | `memukul`→`pukul` |
| `mem-` | `pe…` | W (this covers `memper-` and `mempel-`) | `memperbaiki`→`perbaiki` |
| `men-` | c, d, j, z | W | `mencari`→`cari` |
| `men-` | vowel | `t`+W (peluluhan) | `menulis`→`tulis` |
| `meng-` | g, h, q | W | `menghitung`→`hitung` |
| `meng-` | vowel | W, then `k`+W | `mengambil`→`ambil`, `mengirim`→`kirim` |
| `meny-` | vowel | `s`+W (peluluhan) | `menyapu`→`sapu` |
| `di-`, `ke-`, `se-` | any | W | `dimakan`→`makan`, `kesatuan`→`satuan` |
| `te-`, `be-` | any | W | `bekerja`→`kerja` |
| `pe-` | any | W | `pemain`→`main`, `pekerja`→`kerja` |
| `pem-` | b, f, v | W | `pembeli`→`beli` |
| `pem-` | vowel | `p`+W (peluluhan) | `pemukul`→`pukul` |
| `pen-` | c, d, j, z | W | `pencuri`→`curi` |
| `pen-` | vowel | `t`+W (peluluhan) | `penulis`→`tulis` |
| `peng-` | g, h, q | W | `penghitung`→`hitung` |
| `peng-` | vowel | W, then `k`+W | `pengambil`→`ambil` |
| `peny-` | vowel | `s`+W (peluluhan) | `penyapu`→`sapu` |

**Candidate order inside this stage** (this decides ties, because the first dictionary hit wins):

1. `me-`, then `mem-`, `men-`, `meng-`, `meny-`
2. `di-`, `ke-`, `se-`, `te-`, `be-`
3. `pe-`, then `pem-`, `pen-`, `peng-`, `peny-`

The generic `me-` and `pe-` rules must not preempt their longer allomorphs. Apply the most specific valid prefix rule first: for example, `mem-` handles `memakan`/`memukul`, while `pem-` handles `pemakan`/`pemukul`. Among ambiguous valid candidates produced by one rule, retain a stable order and return the first dictionary hit. Do not reorder without rerunning the tests in 6.7.

### 6.3 Stage "awalan 2": ber-, per-, ter-, bel-, pel-

Apply to every candidate from the previous stage **and** the original word. Each rule strips the prefix and keeps W.

| Prefix | Examples |
|--------|----------|
| `ber-` | `berjalan`→`jalan` |
| `per-` | `perbaiki`→`baiki` |
| `ter-` | `tertulis`→`tulis` |
| `bel-` | `belajar`→`ajar` |
| `pel-` | `pelajaran`→`ajaran` (then `-an` gives `ajar`) |

### 6.4 Stage "akhiran": -lah, -kah, -pun, -ku, -mu, -nya, -i, -kan, -an

Apply to every candidate (original, after prefix 1, after prefix 2). The suffixes form three groups, run in this order; each group strips **at most one** suffix. Check the dictionary after each group.

| Group | Suffixes (test in this order) | Examples |
|-------|-------------------------------|----------|
| A: particle | `-lah`, `-kah`, `-pun` | `bukunyalah`→`bukunya` |
| B: possessive | `-ku`, `-mu`, `-nya` | `bukunya`→`buku` |
| C: derivational | `-i`, `-kan`, `-an` | `makanan`→`makan`, `baiki`→`baik` |

`-kan` is tested before `-an` so `-kan` is not mistaken for `-an` with a stray `k`. Groups let a word lose several suffixes in a row (`makanannya` → `-nya` → `-an` → `makan`). Reject any stripping that would leave fewer than 3 letters. Do not remove a second suffix from the same input candidate in one pass; if multi-suffix stripping is desired, explicitly define which transformed candidate is carried into the next group and record every step.

### 6.5 Reduplication and hyphenated tokens

If the token contains a hyphen (`buku-buku`, `abal-abal`):

1. If the full token is in the dictionary, it is a root word.
2. Otherwise, if both halves are equal, stem one half and return its result, including unresolved status if no dictionary root is found.
3. Otherwise stem each half separately; if the stems are equal, return that stem. If they differ, return the first half's stem only when it is resolved; otherwise keep the original token unresolved.

The trace records the reduplication step with stage `reduplikasi` and rule `redup`. For a changed reduplication, it records the full token as `before` and the returned root as `after`; include the half-word stem's rules in the trace in execution order. If the half-word stem is unresolved, return the original token with status `tidak ditemukan` rather than silently presenting an unvalidated half as a root.

### 6.6 Result and trace format

```python
@dataclass(frozen=True)
class StemStep:
    stage: Literal["awalan 1", "awalan 2", "akhiran", "reduplikasi"]
    rule: str          # e.g. "mem-", "per-", "-i", "-nya"
    before: str        # form before this step
    after: str         # form after this step (after recoding if any)

@dataclass(frozen=True)
class StemResult:
    original: str
    root: str
    status: Literal["kata dasar", "diubah", "tidak ditemukan"]
    steps: tuple[StemStep, ...]

    def trace_text(self) -> str: ...
```

`trace_text()` renders the before/after chain:

| Word | `trace_text()` |
|------|----------------|
| `membeli` | `membeli → mem- → beli` |
| `memperbaiki` | `memperbaiki → mem- → perbaiki → per- → baiki → -i → baik` |
| `bukunya` | `bukunya → -nya → buku` |
| `terbang` (dictionary word) | empty string |
| `xyzabc` (unresolved) | empty string; status is `tidak ditemukan` |

Status values: `kata dasar` (already in the dictionary), `diubah` (stemmed to a dictionary word), `tidak ditemukan` (no dictionary match; original word kept).

### 6.7 Required test words (must pass in `tests/test_stemmer.py`)

| Input | Expected root | Expected steps (rules) |
|-------|---------------|------------------------|
| `makanan` | `makan` | `-an` |
| `memakan` | `makan` | `mem-` |
| `dimakan` | `makan` | `di-` |
| `bukunya` | `buku` | `-nya` |
| `membeli` | `beli` | `mem-` |
| `menulis` | `tulis` | `men-` (with `t` restored) |
| `menyapu` | `sapu` | `meny-` (with `s` restored) |
| `mengambil` | `ambil` | `meng-` |
| `berjalan` | `jalan` | `ber-` |
| `pelajaran` | `ajar` | `pel-`, `-an` |
| `pemukul` | `pukul` | `pem-` (with `p` restored) |
| `terbang` | `terbang` | none (is a dictionary word; must not be over-stemmed) |
| `buku-buku` | `buku` | `redup` |
| `memperbaiki` | `baik` | `mem-`, `per-`, `-i` |
| `memukul` | `pukul` | `mem-` (with `p` restored) |
| `pemakan` | `makan` | `pem-` (must not become `pakan`) |
| `pemain` | `main` | `pe-` |
| `mempelajari` | `ajar` | `mem-`, `pel-`, `-i` |
| `memasak` | `masak` | `mem-` (must not become `asak`) |

Words already in the dictionary must never be altered. If a case fails because the dictionary lacks the root, adjust the test with a comment rather than weakening the algorithm. Ensure test assertions match the defined rule specificity and candidate order; a generic short-prefix rule must not preempt its nasal-allomorph rule.

---

## 7. Retrieval specification

### 7.1 Okapi BM25

Corpus has `N` documents. Each document is a list of root-word tokens after the pipeline.

```
score(D, Q) = Σ over t in Q:  IDF(t) · ( f(t,D) · (k1 + 1) ) / ( f(t,D) + k1 · (1 − b + b · |D| / avgdl) )

IDF(t) = ln( (N − n(t) + 0.5) / (n(t) + 0.5) + 1 )
```

- `f(t,D)`: occurrences of `t` in `D`. `|D|`: number of tokens in `D`. `avgdl`: mean `|D|`. `n(t)`: number of documents containing `t`.
- Documents with score above zero sort first by score descending, then file name ascending. Zero-score documents appear afterward, sorted by file name ascending and marked `Tidak cocok` (as required by F-53).
- Defaults `k1 = 1.5`, `b = 0.75`.
- **[DECISION]** Use the `+1` inside the log so IDF is never negative, even when a term appears in more than half of the documents. Note this in a small "Rumus BM25" expander in the UI.
- **[DECISION]** Sum over the query token list as given, so a repeated query term counts once per occurrence.
- If `avgdl == 0` or `N == 0`, return no results with an empty state.
- Terms not in the corpus vocabulary contribute 0 and are listed as "tidak ada di korpus".
- Ties are broken by file name ascending.

### 7.2 Shared pipeline

The same two calls process documents and queries:

```python
pre = preprocess(text, stopwords)                       # 3 stages, results kept separate (section 8.1)
res = run_pipeline(text, stopwords, stemmer)            # preprocess + stemming -> PipelineResult
```

`PipelineResult` exposes every stage output (folded text, tokens, kept tokens, removed tokens, stem results, root tokens) so the UI renders stages without recomputing.

---

## 8. Target architecture

Legend: **existing** = already in the repo (audit, then fix or adapt); **NEW** = create.

```
indonesian-document-retrieval-bm25/
├── app.py                      # existing → thin shell: set_page_config, inject theme, sidebar, tabs
├── pyproject.toml              # existing → add pytest dev dependency and [tool.pytest.ini_options]
├── requirements.txt            # existing → keep synchronized with pyproject.toml if dependencies change
├── README.md                   # existing → update run instructions and folder layout
├── .streamlit/
│   └── config.toml             # NEW  (content in `context/DESIGN_SYSTEMS.md` section 6)
├── assets/
│   └── theme.css               # NEW  (content in `context/DESIGN_SYSTEMS.md` section 7)
├── data/
│   ├── kamus_dasar.txt         # existing
│   ├── stopwords.txt           # existing
│   └── dokumen_uji/            # existing → default corpus folder; add sample documents
├── context/
│   ├── AGENTS.md               # repository guidance for coding agents
│   ├── PRD.md                  # this file
│   └── DESIGN_SYSTEMS.md       # design system (ASCII I in the filename)
├── modules/
│   ├── __init__.py             # existing
│   ├── file_reader.py          # existing → CLI loaders and preprocessing/count report
│   ├── preprocessor.py         # existing → resource loading, 4-stage pipeline, build_corpus
│   ├── stemmer_as.py           # existing → ArifinSetionoStemmer, StemResult
│   ├── bm25_engine.py          # existing → BM25Index, SearchResult, TermDetail
│   ├── ui_components.py        # NEW  → theme injection and the components in `context/DESIGN_SYSTEMS.md` section 10
│   └── ui_tabs.py              # NEW  → render_documents, render_preprocessing_stemming,
│                               #        render_search (3 tabs)
└── tests/                      # NEW
    ├── test_stemmer.py
    ├── test_preprocessor.py
    ├── test_file_reader.py
    └── test_bm25.py
```

**Layering rule**

| Layer | Files | May import Streamlit? |
|-------|-------|-----------------------|
| NLP core | `file_reader.py`, `preprocessor.py`, `stemmer_as.py`, `bm25_engine.py` | **No** |
| UI | `app.py`, `ui_components.py`, `ui_tabs.py` | Yes |

### Key interfaces (target contract)

```python
# modules/file_reader.py (current prototype contract)
FOLDER_DOKUMEN: str
FILE_STOPWORDS: str
stemmer: Sastrawi stemmer

def load_stopwords() -> set[str]
def load_documents(file_path: str, ext: str) -> str  # PDF, TXT, DOCX via LangChain

def preprocessing_and_count(text: str) -> Counter[str]  # filter + Sastrawi stemming

def process_directory(folder_path=FOLDER_DOKUMEN) -> None  # prints per-file counts

# modules/preprocessor.py
def load_dictionary(path: Path) -> frozenset[str]
def load_stopwords(path: Path) -> frozenset[str]
def case_fold(text: str) -> str
def tokenize(text: str) -> list[str]
def filter_stopwords(tokens: list[str], stopwords: frozenset[str]) -> tuple[list[str], list[str]]  # kept, removed
def preprocess(text: str, stopwords: frozenset[str]) -> PreprocessResult   # 3 stages, each result kept separate
# PreprocessResult(raw, folded, tokens, kept, removed)
def run_pipeline(text, stopwords, stemmer) -> PipelineResult               # preprocess + stemming
# PipelineResult(pre: PreprocessResult, stems: list[StemResult], roots: list[str], root_counts: Counter[str])
def build_corpus(files, stopwords, stemmer) -> dict[str, PipelineResult]  # adapter pending reader API decision

# modules/stemmer_as.py
class ArifinSetionoStemmer:
    def __init__(self, dictionary: frozenset[str]): ...
    def stem(self, word: str) -> StemResult        # StemResult.trace_text() gives before → after

# modules/bm25_engine.py
class BM25Index:
    def __init__(self, docs: dict[str, list[str]], k1: float = 1.5, b: float = 0.75): ...
    def search(self, query_terms: list[str]) -> list[SearchResult]   # sorted by score, descending
    def term_frequencies(self) -> dict[str, Counter[str]]            # doc_id -> root word -> frequency
    def idf(self, term: str) -> float
    def idf_table(self, terms: list[str]) -> list[IdfRow]            # IdfRow(term, n_t, idf)
# SearchResult(doc_id, score, matched_terms, details: list[TermDetail])
# TermDetail(term, n_t, idf, tf, doc_len, avgdl, contribution)
```

### 8.1 Module contracts (specified by the owner)

| Module | Goal | Flow / parameters | Output |
|--------|------|-------------------|--------|
| `modules/stemmer_as.py` | Stemming with the Arifin & Setiono algorithm | Dictionary check → awalan 1 (me-, di-, ke-, se-, te-, be-, pe-, with peluluhan) → awalan 2 (ber-, per-, ter-, bel-, pel-) → akhiran (-lah, -kah, -pun, -ku, -mu, -nya, -i, -kan, -an). Details in section 6. | A `StemResult` per word with a trace of the word **before vs after** stemming (`StemStep` per rule) |
| `modules/preprocessor.py` | Turn raw text into clean tokens | Three stage functions: case folding, tokenizing, filtering (sections 5.2). Stemming is **not** part of these three; it is a separate step done by `stemmer_as.py` and combined in `run_pipeline`. `build_corpus` currently expects a future file-reader interface with `FileInfo.path` and `FileInfo.name`, and a read result exposing `text` and `error`; reconcile this caller with the existing CLI contract before integrating them. | `preprocess()` returns a `PreprocessResult` that keeps the **result of each stage separately** (`folded`, `tokens`, `kept`, `removed`), so the UI can show each stage on its own |
| `modules/bm25_engine.py` | Rank documents against a query | `k1 = 1.5`, `b = 0.75` (defaults; adjustable per F-56). Formula in section 7.1. | Root-word **frequency per document** (`term_frequencies`), the **IDF value** per term (`idf`, `idf_table`), and BM25 scores **sorted from highest to lowest** (`search`) |

### Caching (UI layer only)

- `st.cache_resource`: dictionary, stopwords, and the stemmer instance. Paths come from `Path(__file__).parent / "data"`, not from the current working directory.
- `st.cache_data`: corpus, keyed by the folder path string plus a signature of `(name, size, mtime)` for each file. Name unhashable arguments with a leading underscore (e.g. `_stemmer`).

### Paths

Resolve all project paths from a single `BASE_DIR = Path(__file__).resolve().parent` in `app.py` and pass them down. Resolve the user's folder input against `BASE_DIR` when it is relative.

---

## 9. Copy and error messages (Indonesian)

| Situation | Message |
|-----------|---------|
| Folder does not exist | `Folder tidak ditemukan. Periksa jalur folder di sidebar.` |
| No supported files | `Belum ada dokumen. Tambahkan file PDF, DOCX, atau TXT ke folder ini.` |
| Scanned PDF, no text | `PDF ini tidak berisi teks yang bisa dibaca (kemungkinan hasil pindai).` |
| Legacy `.doc`, no converter | `File .doc lama tidak bisa dibaca di sini. Simpan ulang sebagai .docx.` |
| Corrupt or unreadable file | `File tidak dapat dibaca: <nama file>.` (other files must still load) |
| Empty query | `Tulis kata kunci pencarian terlebih dahulu.` |
| Query empty after filtering | `Semua kata dalam kueri adalah stopword. Coba kata kunci lain.` |
| No document scored above 0 | `Tidak ada dokumen yang cocok dengan kueri ini.` |

Tone rules are in `context/DESIGN_SYSTEMS.md` section 8.

---

## 10. Non-functional requirements

- **Performance:** dictionary load under 1 s; indexing 20 documents of about 10 pages each under 10 s on a laptop; stemming results cached so changing a tab does not recompute.
- **Robustness:** one unreadable file never breaks the app. Encoding for TXT: try `utf-8`, then `utf-8-sig`, then `latin-1`.
- **Determinism:** same input gives the same ranking.
- **Platform compatibility:** use `pathlib` for paths, explicit `encoding=`, and no shell-specific commands in code. Handle `PermissionError` when a file is open in another program (for example a `.docx` open in Word) as an unreadable file, not a crash. The demo target is Windows; do not imply all paths are portable between operating systems.
- **Accessibility and visuals:** follow `context/DESIGN_SYSTEMS.md` section 9.
- **Testing:** `pytest` unit tests for stemmer, preprocessor, file reader and BM25 (hand-computed expected values for a 3-document toy corpus). Tests create their own PDF/DOCX fixtures in `tmp_path` (with PyMuPDF and `python-docx`), so no binary files are committed.

---

## 11. Acceptance criteria

1. Pointing the sidebar at `data/dokumen_uji` lists all `.pdf`, `.docx`, `.doc`, `.txt` files with size. (R5)
2. Selecting a file shows its raw text; a PDF, a DOCX and a TXT sample all work. (R3, R4)
3. Tab 2 (`Preprocessing & Stemming`) shows all four stages in order (case folding, tokenizing, filtering, stemming) with counts, the stemming table (sebelum vs sesudah with rule trace), and the root-word frequency table (`kata dasar + jumlah`) directly on screen. (R1, R6, R7, R8)
4. Every test word in section 6.7 passes and `trace_text()` matches section 6.6. (R1, R8)
5. Tab 2 also shows the root-word count summary across all files in the folder. (R7)
6. Tab 3 (`Pencarian BM25`) shows the processed query and a ranking table (`Peringkat`, `Nama File`, `Skor BM25`, `Cuplikan`) where a keyword appearing in only one sample document ranks that document first with a score above 0. The detail view shows IDF, tf, document length, `avgdl` and per-term contribution that sum to the score, and the page shows the root-word frequency per document and the IDF table. Results are sorted by score, highest first. (R2, R9)
7. A stopword-only query and an empty query show the messages from section 9.
8. Corrupt or unsupported files produce a message, not a traceback.
9. The UI matches `context/DESIGN_SYSTEMS.md` (dark theme, token states, score bars).
10. `uv run streamlit run app.py` starts the app from a clean checkout, and `uv run pytest` passes.

---

## 12. Build order

1. **For a full app implementation only:** audit `app.py` and the four modules (section 3.2). Run `uv run python -c "import modules.stemmer_as, modules.preprocessor, modules.bm25_engine, modules.file_reader"` and report import errors. The current `file_reader.py` imports Sastrawi at module load, which is not declared in the project dependencies; account for that known prototype limitation. For a focused task, inspect and test only the relevant scope. Continue implementation without waiting for confirmation when the requested scope is clear.
2. Add `[tool.pytest.ini_options]` and the `pytest` dev dependency to `pyproject.toml`. When implementing the UI, create `.streamlit/config.toml` and `assets/theme.css` from `context/DESIGN_SYSTEMS.md`.
3. As part of a full app implementation, add 4 to 6 small sample documents to `data/dokumen_uji/`: at least 3 `.txt` files on different topics (each 150 to 400 words, with some words that appear in only one file so search tests can rank it first). Add a `.docx` sample too, generated with `python-docx`. Keep `.gitkeep`. Do not generate sample documents for unrelated or focused code tasks.
4. `modules/preprocessor.py`: `load_dictionary`, `load_stopwords` with normalization. Test that the malformed `oper "v,"` line is dropped and all valid entries are retained; derive exact counts from the current source files rather than hard-coding stale counts. Validate regex examples against the actual data before treating specific dictionary words as invariants.
5. `modules/preprocessor.py`: case folding, tokenizing, filtering, `preprocess`, `build_corpus`, and `tests/test_preprocessor.py`.
6. `modules/stemmer_as.py` and `tests/test_stemmer.py` (section 6.7).
7. Decide whether to preserve the existing CLI contract in `modules/file_reader.py` or migrate it to the UI API (`read_file`, `list_files`) required by the document-source and corpus features. If migrating, update `build_corpus`, callers, dependencies, and `tests/test_file_reader.py` together.
8. `modules/bm25_engine.py` and `tests/test_bm25.py`.
9. `modules/ui_components.py` per `context/DESIGN_SYSTEMS.md` section 10.
10. `modules/ui_tabs.py`: the three tabs in order (`Dokumen`, `Preprocessing & Stemming`, `Pencarian BM25`), ensuring all required outputs are visible on screen.
11. Reduce `app.py` to the shell, update `README.md`, run the acceptance checklist in section 11 and report any failures.

---

## 13. Open questions for the owner

1. **Stemmer details:** confirm the exact peluluhan (recoding) cases in section 6.2 and suffix group order in section 6.4 against the lecturer's reference before treating the tests as authoritative.
2. **Legacy `.doc` files:** is LibreOffice installed on the demo machine? If not, only `.docx` will be readable.
3. **Existing code and assignment outputs:** verify any lecturer-required module names or output formats before changing the existing prototypes.
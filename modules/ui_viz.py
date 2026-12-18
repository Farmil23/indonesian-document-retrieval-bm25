"""Interactive algorithm labs and self-assessment panel (Streamlit UI)."""

import html
import math
import time
from collections import Counter
from pathlib import Path

import streamlit as st

from modules.algo_viz import STEM_CASES, Check, reference_bm25, run_self_tests, score_summary, trace_stem
from modules.bm25_engine import BM25Index
from modules.preprocessor import case_fold, filter_stopwords, tokenize

CSS = """
<style>
.lv-card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 18px;margin:10px 0;
  animation:lvIn .45s ease both}
.lv-card.hit{border-color:var(--ok);box-shadow:0 0 0 1px var(--ok) inset,0 0 22px rgba(79,209,181,.14)}
.lv-card.skip{opacity:.45}
@keyframes lvIn{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
.lv-h{display:flex;gap:10px;align-items:center;font-weight:700;font-size:15px;margin-bottom:8px}
.lv-n{background:var(--accent);color:#0B1220;border-radius:50%;width:26px;height:26px;display:inline-flex;
  align-items:center;justify-content:center;font-size:13px;flex:none}
.lv-card.hit .lv-n{background:var(--ok)}
.lv-chip{display:inline-flex;flex-direction:column;align-items:flex-start;margin:3px 6px 3px 0;padding:5px 11px;
  border-radius:8px;border:1px solid var(--border);background:var(--surface-raised);font-family:var(--font-mono);
  font-size:13px;animation:lvIn .4s ease both}
.lv-chip em{font-style:normal;font-size:10.5px;color:var(--text-muted);margin-top:1px}
.lv-chip.hit{border-color:var(--ok);background:rgba(79,209,181,.14);color:var(--ok)}
.lv-chip.new{border-color:var(--changed);color:var(--changed)}
.lv-chip.rm{border-color:var(--bad);color:var(--bad);text-decoration:line-through;opacity:.75}
.lv-chip.dead{opacity:.6}
.lv-arrow{color:var(--accent);font-family:var(--font-mono);font-size:13px}
.lv-flow{font-family:var(--font-mono);font-size:15px;line-height:2}
.lv-mut{color:var(--text-muted);font-size:13px}
.lv-big{font-size:30px;font-weight:700;color:var(--ok);font-family:var(--font-mono)}
.lv-bar{height:20px;border-radius:6px;background:linear-gradient(90deg,#8C9BFF,#4FD1B5);transition:width .8s ease;
  min-width:3px}
.lv-row{display:grid;grid-template-columns:34px 1fr 90px;gap:10px;align-items:center;margin:8px 0}
.lv-tbl{width:100%;border-collapse:collapse;font-size:13px;font-family:var(--font-mono)}
.lv-tbl th,.lv-tbl td{border-bottom:1px solid var(--border);padding:6px 8px;text-align:left}
.lv-tbl th{color:var(--text-muted);font-weight:500}
.lv-ring{width:150px;height:150px;border-radius:50%;display:flex;align-items:center;justify-content:center;
  background:conic-gradient(var(--c) calc(var(--p)*1%),var(--surface-raised) 0)}
.lv-ring div{width:118px;height:118px;border-radius:50%;background:var(--bg);display:flex;flex-direction:column;
  align-items:center;justify-content:center;font-size:30px;font-weight:700}
.lv-ring small{font-size:12px;color:var(--text-muted);font-weight:400}
.lv-chk{display:grid;grid-template-columns:26px 1fr;gap:8px;padding:7px 0;border-bottom:1px solid var(--border);
  animation:lvIn .3s ease both}
.lv-ok{color:var(--ok);font-weight:700}.lv-no{color:var(--bad);font-weight:700}
</style>
"""


def _md(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def _e(s: object) -> str:
    return html.escape(str(s))


def _chip(text: str, kind: str = "", sub: str = "", delay: float = 0.0) -> str:
    sub_html = f"<em>{_e(sub)}</em>" if sub else ""
    return f'<span class="lv-chip {kind}" style="animation-delay:{delay:.2f}s">{_e(text)}{sub_html}</span>'


def _card(num: str, title: str, body: str, cls: str = "") -> None:
    _md(f'<div class="lv-card {cls}"><div class="lv-h"><span class="lv-n">{num}</span>{_e(title)}</div>{body}</div>')


def _play(render, steps: int, delay: float) -> None:
    ph = st.empty()
    for s in range(1, steps + 1):
        with ph.container():
            render(s)
        time.sleep(delay)


# ================================================================= STEMMER LAB
def _render_stem(word: str, stemmer, step: int) -> None:
    tr = trace_stem(stemmer, word)
    r = tr.result
    _card("1", "Cek kamus", (
        f'Apakah <b>{_e(tr.word)}</b> sudah kata dasar? '
        + ('<span class="lv-ok">YA → langsung selesai, tidak diubah.</span>' if tr.in_dict
           else '<span class="lv-mut">Belum ada di kamus → lanjut ke pengupasan imbuhan.</span>')),
        "hit" if tr.in_dict else "")
    if step < 2:
        return
    if tr.hyphen and tr.halves:
        a, b = tr.halves
        _card("↻", "Kata ulang (reduplikasi)", (
            f'Dibelah di tanda hubung: {_chip(a.original, "", a.status)} + {_chip(b.original, "", b.status)}<br>'
            f'<span class="lv-mut">Akar paruh pertama: <b>{_e(a.root)}</b> · paruh kedua: <b>{_e(b.root)}</b></span>'))
    elif tr.too_short:
        _card("–", "Terlalu pendek", '<span class="lv-mut">Kata &lt; 4 huruf tidak dikupas.</span>')
    for i, stg in enumerate(tr.stages, start=2):
        if step < i:
            return
        if stg.skipped:
            _card(str(i), stg.label, '<span class="lv-mut">Dilewati — akar sudah ditemukan di tahap sebelumnya.</span>', "skip")
            continue
        chips = "".join(
            _chip(c.form, "hit" if c.in_dict and c.rule != "tanpa perubahan" else ("dead" if c.rule == "tanpa perubahan" else "new"),
                  f"{c.rule} ← {c.parent}" if c.rule != "tanpa perubahan" else "dipertahankan", k * 0.07)
            for k, c in enumerate(stg.cands))
        verdict = (f'<div style="margin-top:6px" class="lv-ok">✔ Ketemu di kamus: {_e(stg.hit)}</div>' if stg.hit
                   else '<div class="lv-mut" style="margin-top:6px">✘ Belum ada kandidat di kamus — kandidat diteruskan ke tahap berikut.</div>')
        _card(str(i), stg.label, chips + verdict, "hit" if stg.hit else "")
    if step >= 5:
        chain = r.trace_text() or "(tidak ada langkah)"
        colour = "var(--ok)" if r.status != "tidak ditemukan" else "var(--bad)"
        _card("✓", "Hasil akhir", (
            f'<span class="lv-big" style="color:{colour}">{_e(r.original)} → {_e(r.root)}</span> '
            f'<span class="lv-mut">· status: {_e(r.status)}</span><div class="lv-flow">{_e(chain)}</div>'), "hit")


def render_lab_stemmer(stemmer) -> None:
    _md(CSS)
    st.subheader("Lab Stemmer — lihat algoritma bekerja langkah demi langkah")
    st.caption("Setiap tahap menampilkan semua kandidat yang dibangkitkan, mana yang cocok kamus, dan mana yang diteruskan.")
    c1, c2 = st.columns([2, 3])
    ex = c1.selectbox("Contoh kata uji", [w for w, _, _ in STEM_CASES] + ["(ketik sendiri)"], index=13)
    word = c1.text_input("Kata", value="" if ex == "(ketik sendiri)" else ex, key=f"stw_{ex}").strip().lower()
    if not word:
        c2.info("Ketik sebuah kata Indonesia berimbuhan.")
        return
    speed = c1.slider("Jeda animasi (detik)", 0.3, 2.0, 0.9, 0.1)
    play = c1.button("▶ Putar animasi", type="primary", use_container_width=True)
    step = c1.slider("Langkah manual (1–5)", 1, 5, 5)
    with c2:
        if play:
            _play(lambda s: _render_stem(word, stemmer, s), 5, speed)
        else:
            _render_stem(word, stemmer, step)


# ================================================================= PROSES LAB
DETAIL_LIMIT, BAR_LIMIT = 5, 15


def _render_process(step: int, query: str, stopwords, stemmer, corpus, k1: float, b: float) -> None:
    docs = {n: r.roots for n, r in corpus.items()}
    folded = case_fold(query)
    tokens = tokenize(folded)
    kept, removed = filter_stopwords(tokens, stopwords)
    stems = [stemmer.stem(t) for t in kept]
    q = [s.root for s in stems]

    _card("1", "Kueri mentah", f'<div class="lv-flow">{_e(query)}</div>')
    if step >= 2:
        _card("2", "Case folding → huruf kecil", f'<div class="lv-flow">{_e(folded)}</div>')
    if step >= 3:
        _card("3", f"Tokenizing → {len(tokens)} token", "".join(_chip(t, "", "", i * .06) for i, t in enumerate(tokens)))
    if step >= 4:
        rmset = Counter(removed)
        chips, used = [], Counter()
        for i, t in enumerate(tokens):
            gone = t in stopwords
            chips.append(_chip(t, "rm" if gone else "hit", "stopword" if gone else "dipakai", i * .06))
        _card("4", f"Filtering stopword → {len(kept)} dipakai, {sum(rmset.values())} dibuang", "".join(chips))
    if step >= 5:
        rows = "".join(
            f'<span style="display:inline-block;margin-right:10px">{_chip(s.original, "dead", s.status)}'
            f'<span class="lv-arrow">→</span> {_chip(s.root, "hit" if s.status != "tidak ditemukan" else "rm", s.trace_text() or "tanpa langkah")}</span>'
            for s in stems)
        _card("5", "Stemming Arifin–Setiono → akar kata kueri", rows or '<span class="lv-mut">Kueri kosong setelah filtering.</span>')
    if not q or step < 6:
        return
    idx = BM25Index(docs, k1, b)
    n_docs = idx.n_docs
    idf_rows = "".join(
        f"<tr><td>{_e(t)}</td><td>{idx._document_frequencies[t]}</td><td>ln(({n_docs}−{idx._document_frequencies[t]}+0,5)/"
        f"({idx._document_frequencies[t]}+0,5)+1)</td><td><b>{idx.idf(t):.4f}</b></td></tr>"
        for t in dict.fromkeys(q))
    _card("6", "Statistik korpus & IDF", (
        f'<div class="lv-flow">N = <b>{n_docs}</b> · avgdl = <b>{idx.avgdl:.2f}</b> · k1 = <b>{k1}</b> · b = <b>{b}</b></div>'
        f'<table class="lv-tbl"><tr><th>term</th><th>n(t)</th><th>rumus IDF</th><th>IDF</th></tr>{idf_rows}</table>'))
    if step < 7:
        return
    results = idx.search(q)
    _md('<div class="lv-h" style="margin-top:14px"><span class="lv-n">7</span>Hitung skor BM25 per dokumen</div>')
    detail_docs = [r for r in results if r.score > 0][:DETAIL_LIMIT]
    for r in detail_docs:
        rows = ""
        for d in r.details:
            f = (f"{d.idf:.3f} × ({d.tf}×{k1 + 1:.1f}) / ({d.tf} + {k1}×(1−{b}+{b}×{d.doc_len}/{d.avgdl:.1f}))"
                 if d.tf else "tf = 0 → 0")
            rows += f"<tr><td>{_e(d.term)}</td><td>{d.tf}</td><td>{d.doc_len}</td><td>{f}</td><td><b>{d.contribution:.4f}</b></td></tr>"
        with st.expander(f"{r.doc_id} — skor {r.score:.4f}", expanded=r.score > 0 and r is results[0]):
            _md(f'<table class="lv-tbl"><tr><th>term</th><th>tf</th><th>|d|</th><th>IDF × tf·(k1+1) / (tf + k1·(1−b+b·|d|/avgdl))</th>'
                f'<th>kontribusi</th></tr>{rows}<tr><td colspan="4" style="text-align:right">Σ skor</td><td><b>{r.score:.4f}</b></td></tr></table>')
    if len(results) > len(detail_docs):
        rest = results[len(detail_docs):]
        st.caption(f"Rincian per term ditampilkan untuk {len(detail_docs)} dokumen teratas. "
                   f"{len(rest)} dokumen lain tetap dihitung dengan rumus yang sama (lihat peringkat di bawah).")
    if step >= 8:
        results = results[:BAR_LIMIT]
        top = max((r.score for r in results), default=0) or 1
        bars = "".join(
            f'<div class="lv-row"><b>#{i}</b><div><div style="font-size:13px;margin-bottom:3px">{_e(r.doc_id)}</div>'
            f'<div class="lv-bar" style="width:{100 * r.score / top:.1f}%"></div></div><b style="font-family:var(--font-mono)">{r.score:.4f}</b></div>'
            for i, r in enumerate(results, 1))
        ref = reference_bm25(docs, q, k1, b)
        diff = max(abs(ref[r.doc_id] - r.score) for r in results)
        _card("8", "Peringkat akhir", bars + (
            f'<div class="lv-mut">Verifikasi silang dengan implementasi pembanding independen: selisih maks {diff:.1e} '
            f'{"✔ cocok" if diff < 1e-9 else "✘ berbeda"}</div>'), "hit")


def render_lab_process(corpus, stopwords, stemmer, k1: float, b: float) -> None:
    _md(CSS)
    st.subheader("Lab Proses — dari kueri mentah sampai peringkat")
    st.caption("Semua tahap dijalankan live di atas korpus kamu: folding → token → filter → stemming → IDF → skor → ranking.")
    if not corpus:
        st.info("Belum ada dokumen yang terbaca.")
        return
    c1, c2, c3 = st.columns([4, 1.4, 1.4])
    query = c1.text_input("Kueri", value="Penerapan kecerdasan buatan untuk meningkatkan efisiensi belajar siswa")
    speed = c2.slider("Jeda (detik)", 0.4, 2.5, 1.2, 0.1)
    step = c3.slider("Langkah", 1, 8, 8)
    if st.button("▶ Putar animasi proses", type="primary"):
        _play(lambda s: _render_process(s, query, stopwords, stemmer, corpus, k1, b), 8, speed)
    else:
        _render_process(step, query, stopwords, stemmer, corpus, k1, b)


# ================================================================= PENILAIAN
def _render_checks(checks: list[Check], animate: bool, delay: float = 0.06) -> None:
    pct, grade = score_summary(checks)
    ph_score = st.empty()
    colour = "var(--ok)" if pct >= 80 else "var(--changed)" if pct >= 60 else "var(--bad)"
    passed = sum(c.ok for c in checks)

    def ring(p: float, label: str) -> None:
        ph_score.markdown(
            f'<div style="display:flex;gap:24px;align-items:center"><div class="lv-ring" style="--p:{p:.0f};--c:{colour}">'
            f"<div>{p:.0f}<small>nilai {label}</small></div></div><div><div class='lv-big'>Nilai mandiri: {grade}</div>"
            f"<div class='lv-mut'>{passed} dari {len(checks)} pemeriksaan lulus · dihitung langsung dari kode & dokumen yang sedang dimuat, "
            f"bukan angka tetap.</div></div></div>", unsafe_allow_html=True)

    groups: dict[str, list[Check]] = {}
    for c in checks:
        groups.setdefault(c.group, []).append(c)
    if not animate:
        ring(pct, grade)
    holders = {}
    for g, items in groups.items():
        with st.expander(f"{g} — {sum(c.ok for c in items)}/{len(items)} lulus", expanded=animate or any(not c.ok for c in items)):
            holders[g] = st.empty()
    running, total_w = 0, sum(c.weight for c in checks)
    for g, items in groups.items():
        rows = ""
        for c in items:
            rows += (f'<div class="lv-chk"><span class="{"lv-ok" if c.ok else "lv-no"}">{"✔" if c.ok else "✘"}</span>'
                     f'<div><b>{_e(c.name)}</b> <span class="lv-mut">{_e(c.req)}</span><div class="lv-mut">{_e(c.detail)}</div></div></div>')
            if animate:
                running += c.weight * c.ok
                ring(100 * running / total_w, "berjalan")
                holders[g].markdown(rows, unsafe_allow_html=True)
                time.sleep(delay)
        holders[g].markdown(rows, unsafe_allow_html=True)
    if animate:
        ring(pct, grade)

    st.markdown("#### Pemenuhan kebutuhan tugas")
    req = {"R1": "Stemming Arifin–Setiono", "R2": "Okapi BM25", "R3": "Baca pdf/docx/txt", "R4": "Baca satu file",
           "R5": "Daftar file di folder", "R6": "Preprocessing 4 tahap", "R7": "Kata dasar + jumlah",
           "R8": "Hasil stemming tampil", "R9": "Perhitungan kemiripan kueri–dokumen"}
    cols = st.columns(3)
    for i, (rid, label) in enumerate(req.items()):
        rel = [c for c in checks if rid in c.req.split(",")]
        ok = bool(rel) and all(c.ok for c in rel)
        cols[i % 3].markdown(f"{'✅' if ok else '❌'} **{rid}** · {label}  \n<span class='lv-mut'>{sum(c.ok for c in rel)}/{len(rel)} bukti</span>",
                             unsafe_allow_html=True)


def render_assessment(stemmer, stopwords, files, read_results, corpus, k1: float, b: float) -> None:
    _md(CSS)
    st.subheader("Penilaian Mandiri — bukti bahwa sistem benar-benar berjalan")
    st.caption("Aplikasi menguji dirinya sendiri: 19 kata uji stemmer, aturan preprocessing, verifikasi BM25 dengan hitungan manual & "
               "implementasi pembanding, serta integritas data. Tidak ada hasil yang ditulis manual.")
    checks = run_self_tests(stemmer, stopwords, files, read_results, corpus, k1, b)
    animate = st.button("▶ Jalankan ulang penilaian dengan animasi", type="primary")
    _render_checks(checks, animate)


# ================================================================= DOCUMENT SWITCHER
_ICON = {".pdf": "📕", ".docx": "📘", ".doc": "📘", ".txt": "📄"}
SCOPE_CSS = """<style>
.sc{display:flex;gap:10px;align-items:center;padding:9px 14px;border-radius:10px;margin:2px 0 14px;font-size:13.5px;
 border:1px solid var(--border);background:var(--surface)}
.sc.one{border-left:4px solid var(--changed)}.sc.all{border-left:4px solid var(--ok)}.sc.free{border-left:4px solid var(--accent)}
.sc b{font-weight:700}.dsw{font-size:11.5px;color:var(--text-muted);text-align:center;margin-top:-6px}
</style>"""


def scope_banner(kind: str, text: str) -> None:
    """kind: 'one' (follows active document), 'all' (uses whole corpus), 'free' (independent)."""
    icon = {"one": "📌 Mengikuti dokumen aktif", "all": "🌐 Memakai semua dokumen", "free": "🧪 Tidak terikat dokumen"}[kind]
    _md(SCOPE_CSS + f'<div class="sc {kind}"><b>{icon}</b><span class="lv-mut">{_e(text)}</span></div>')


CARD_LIMIT = 8  # more documents than this -> searchable dropdown instead of one button per file


def _compact_switcher(files, names, read_results, corpus) -> None:
    def step(delta: int) -> None:
        i = names.index(st.session_state["active_doc"])
        st.session_state["active_doc"] = names[(i + delta) % len(names)]

    c1, c2, c3 = st.columns([1, 8, 1])
    c1.button("◀", key="doc_prev", on_click=step, args=(-1,), use_container_width=True, help="Dokumen sebelumnya")
    c3.button("▶", key="doc_next", on_click=step, args=(1,), use_container_width=True, help="Dokumen berikutnya")
    c2.selectbox("Dokumen aktif", names, key="active_doc", label_visibility="collapsed",
                 format_func=lambda n: f"{names.index(n) + 1:>3}/{len(names)} · {_ICON.get(Path(n).suffix.lower(), '📄')} {n}")
    cur = st.session_state["active_doc"]
    f = next(x for x in files if x.name == cur)
    res, pipe = read_results.get(cur), corpus.get(cur)
    words = len(res.text.split()) if res and not res.error else 0
    pages = f" · {res.pages} hlm" if res and res.pages else ""
    roots = f" · {len(pipe.root_counts)} akar unik" if pipe else ""
    st.caption(f"{f.ext[1:].upper()}{pages} · {words:,} kata{roots} · ketik di kotak untuk mencari nama file")


def render_doc_switcher(files, read_results, corpus) -> str | None:
    """Card strip to choose the active document. Returns the active file name."""
    names = [f.name for f in files]
    if not names:
        return None
    if st.session_state.get("active_doc") not in names:
        st.session_state["active_doc"] = names[0]
    _md(SCOPE_CSS)
    st.markdown("**Dokumen aktif** <span class='lv-mut'>· dipakai tab Dokumen &amp; Preprocessing. "
                "Pencarian BM25 tetap memakai semua dokumen.</span>", unsafe_allow_html=True)
    if len(files) > CARD_LIMIT:
        _compact_switcher(files, names, read_results, corpus)
        return st.session_state["active_doc"]
    per_row = 4
    for start in range(0, len(files), per_row):
        cols = st.columns(per_row)
        for col, f in zip(cols, files[start:start + per_row]):
            res, pipe = read_results.get(f.name), corpus.get(f.name)
            label = f"{_ICON.get(f.ext, '📄')} {f.name if len(f.name) <= 30 else f.name[:28] + '…'}"
            active = st.session_state["active_doc"] == f.name
            if col.button(label, key=f"pick_{f.name}", type="primary" if active else "secondary",
                          use_container_width=True, help=f.name):
                st.session_state["active_doc"] = f.name
                st.rerun()
            words = len(res.text.split()) if res and not res.error else 0
            pages = f" · {res.pages} hlm" if res and res.pages else ""
            roots = f" · {len(pipe.root_counts)} akar" if pipe else ""
            col.markdown(f'<div class="dsw">{f.ext[1:].upper()}{pages} · {words:,} kata{roots}</div>', unsafe_allow_html=True)
    return st.session_state["active_doc"]

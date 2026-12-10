"""Three-tab Streamlit views for document inspection, preprocessing, and BM25 search."""

import re

import pandas as pd
import streamlit as st

from modules.bm25_engine import BM25Index
from modules.file_reader import FileInfo, ReadResult
from modules.preprocessor import PipelineResult, run_pipeline
from modules.stemmer_as import ArifinSetionoStemmer
from modules.ui_components import (
    empty_state,
    format_decimal,
    format_int,
    funnel_strip,
    metric_row,
    mixed_stem_chips,
    result_list,
    section_header,
    stem_table,
    token_chips,
)


def _make_snippet(raw_text: str, query_terms: list[str], max_len: int = 140) -> str:
    """Extract a short plain-text excerpt around the first matched term."""
    clean = re.sub(r"\s+", " ", raw_text).strip()
    if not clean:
        return "–"
    lower = clean.lower()
    for term in query_terms:
        idx = lower.find(term.lower())
        if idx != -1:
            start = max(0, idx - 40)
            end = min(len(clean), start + max_len)
            excerpt = clean[start:end].strip()
            if start > 0:
                excerpt = "…" + excerpt
            if end < len(clean):
                excerpt = excerpt + "…"
            return excerpt
    return clean[:max_len].strip() + ("…" if len(clean) > max_len else "")


def render_documents(
    files: list[FileInfo],
    read_results: dict[str, ReadResult],
    active_name: str | None,
) -> None:
    """Tab 1: Daftar file di folder dan isi mentah dokumen aktif."""
    section_header("Dokumen di folder", "Daftar berkas yang didukung (.pdf, .docx, .doc, .txt).")
    table_rows = [
        {
            "Nama file": f.name,
            "Tipe": f.ext.lstrip(".").upper(),
            "Ukuran (KB)": round(f.size_kb, 2),
            "Karakter": len(read_results[f.name].text) if f.name in read_results else 0,
        }
        for f in files
    ]
    st.dataframe(
        pd.DataFrame(table_rows),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Ukuran (KB)": st.column_config.NumberColumn("Ukuran (KB)", format="%.2f"),
            "Karakter": st.column_config.NumberColumn("Karakter", format="%d"),
        },
    )

    if not active_name or active_name not in read_results:
        empty_state("Pilih dokumen di sidebar untuk melihat isinya.")
        return

    res = read_results[active_name]
    section_header(f"Isi dokumen: {active_name}")
    if res.error:
        empty_state(res.error, kind="error")
        return

    word_count = len(res.text.split())
    pages_display = format_int(res.pages) if res.pages is not None else "–"
    metric_row(
        [
            ("Karakter", len(res.text)),
            ("Kata", word_count),
            ("Halaman", pages_display),
        ]
    )
    st.text_area(
        "Teks mentah dokumen",
        value=res.text,
        height=360,
        disabled=True,
        label_visibility="collapsed",
    )


def render_preprocessing_stemming(
    active_name: str | None,
    raw_text: str,
    pipeline_res: PipelineResult | None,
    all_corpus: dict[str, PipelineResult],
    stemmer: ArifinSetionoStemmer,
) -> None:
    """Tab 2: Case folding, tokenizing, filtering, tabel stemming, dan kata dasar + jumlah."""
    if not active_name or pipeline_res is None:
        empty_state("Pilih dokumen yang dapat dibaca untuk melihat hasil preprocessing.")
        return

    pre = pipeline_res.pre
    funnel_strip(
        chars=len(raw_text),
        tokens=len(pre.tokens),
        kept=len(pre.kept),
        unique_roots=len(pipeline_res.root_counts),
    )

    section_header("1. Case folding", "Mengubah seluruh huruf menjadi huruf kecil (500 karakter pertama).")
    col_before, col_after = st.columns(2)
    with col_before:
        st.caption("Sebelum")
        st.text_area(
            "Sebelum case folding",
            value=raw_text[:500],
            height=160,
            disabled=True,
            label_visibility="collapsed",
        )
    with col_after:
        st.caption("Sesudah")
        st.text_area(
            "Sesudah case folding",
            value=pre.folded[:500],
            height=160,
            disabled=True,
            label_visibility="collapsed",
        )

    section_header("2. Tokenizing", "Menghapus URL, angka, tanda baca, dan token di bawah 2 karakter.")
    metric_row([("Token", len(pre.tokens))])
    token_chips(pre.tokens, "kept")

    section_header("3. Filtering", "Membuang stopword berdasarkan data/stopwords.txt.")
    metric_row([("Dipertahankan", len(pre.kept)), ("Dihapus", len(pre.removed))])
    col_kept, col_removed = st.columns(2)
    with col_kept:
        st.caption("Token dipertahankan")
        token_chips(pre.kept, "kept")
    with col_removed:
        st.caption("Stopword dihapus")
        token_chips(pre.removed, "removed")

    section_header("4. Stemming", "Stemming Arifin–Setiono tervalidasi kamus dasar.")
    metric_row([("Kata dasar unik", len(pipeline_res.root_counts))])
    mixed_stem_chips(pipeline_res.stems)

    section_header("Tabel stemming (sebelum vs sesudah)", "Perbandingan kata asal, kata dasar, status, frekuensi, dan jejak aturan.")
    stem_df = stem_table(pipeline_res.stems)
    if not stem_df.empty:
        st.download_button(
            "Unduh CSV stemming",
            data=stem_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"stemming_{active_name}.csv",
            mime="text/csv",
        )

    with st.expander("Uji satu kata"):
        test_word = st.text_input("Masukkan satu kata", key="single_word_tester")
        if test_word.strip():
            result = stemmer.stem(test_word.strip())
            st.write(f"**Kata dasar:** `{result.root}`  |  **Status:** `{result.status}`")
            trace = result.trace_text()
            st.code(trace if trace else "(tidak ada perubahan aturan)", language="text")

    section_header("Kata dasar + jumlah", "Frekuensi kemunculan kata dasar pada dokumen aktif.")
    unresolved_roots = {s.root for s in pipeline_res.stems if s.status == "tidak ditemukan"}
    unresolved_token_count = sum(1 for s in pipeline_res.stems if s.status == "tidak ditemukan")
    metric_row(
        [
            ("Total kata dasar", len(pipeline_res.roots)),
            ("Kata dasar unik", len(pipeline_res.root_counts)),
            ("Tidak ditemukan", unresolved_token_count),
        ]
    )

    root_rows = [
        {
            "Kata dasar": root,
            "Frekuensi": freq,
            "Status": "tidak ditemukan" if root in unresolved_roots else "tervalidasi",
        }
        for root, freq in pipeline_res.root_counts.most_common()
    ]
    root_df = pd.DataFrame(root_rows, columns=["Kata dasar", "Frekuensi", "Status"])
    if not root_df.empty:
        st.dataframe(
            root_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Frekuensi": st.column_config.NumberColumn("Frekuensi", format="%d"),
            },
        )
        st.download_button(
            "Unduh CSV kata dasar",
            data=root_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"kata_dasar_{active_name}.csv",
            mime="text/csv",
        )

        top15 = root_df.head(15).sort_values("Frekuensi", ascending=True)
        st.caption("15 kata dasar terbanyak")
        st.bar_chart(top15, x="Kata dasar", y="Frekuensi", horizontal=True, color="#8C9BFF")

    section_header("Ringkasan semua dokumen")
    summary_rows = [
        {
            "Nama file": name,
            "Setelah filtering": len(res.pre.kept),
            "Kata dasar unik": len(res.root_counts),
            "Total kata dasar": len(res.roots),
        }
        for name, res in all_corpus.items()
    ]
    st.dataframe(
        pd.DataFrame(summary_rows),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Setelah filtering": st.column_config.NumberColumn("Setelah filtering", format="%d"),
            "Kata dasar unik": st.column_config.NumberColumn("Kata dasar unik", format="%d"),
            "Total kata dasar": st.column_config.NumberColumn("Total kata dasar", format="%d"),
        },
    )


def render_search(
    all_corpus: dict[str, PipelineResult],
    raw_texts: dict[str, str],
    stopwords: frozenset[str],
    stemmer: ArifinSetionoStemmer,
    k1: float,
    b: float,
) -> None:
    """Tab 3: Hasil query dan tabel ranking Okapi BM25."""
    section_header("Pencarian BM25", "Masukkan kueri untuk memeringkat seluruh dokumen di folder.")
    if not all_corpus:
        empty_state("Belum ada dokumen yang dapat diindeks di folder ini.")
        return

    with st.form("bm25_search_form", clear_on_submit=False):
        col_input, col_btn = st.columns([5, 1])
        query_text = col_input.text_input(
            "Kueri pencarian",
            placeholder="Contoh: kecerdasan buatan pendidikan",
            label_visibility="collapsed",
        )
        submitted = col_btn.form_submit_button("Cari", type="primary", use_container_width=True)

    if not submitted and not query_text.strip():
        empty_state("Tulis kata kunci pencarian terlebih dahulu.")
        return

    if not query_text.strip():
        empty_state("Tulis kata kunci pencarian terlebih dahulu.")
        return

    q_res = run_pipeline(query_text, stopwords, stemmer)
    if not q_res.roots:
        empty_state("Semua kata dalam kueri adalah stopword. Coba kata kunci lain.")
        return

    st.caption("Kueri setelah diproses:")
    token_chips(q_res.roots, "query")

    index = BM25Index({name: res.roots for name, res in all_corpus.items()}, k1=k1, b=b)
    if index.n_docs == 0 or index.avgdl == 0:
        empty_state("Tidak ada dokumen yang memiliki kata dasar untuk diindeks.")
        return

    st.caption(
        f"N = {format_int(index.n_docs)}  |  avgdl = {format_decimal(index.avgdl, 2)}  |  "
        f"k1 = {format_decimal(k1, 2)}  |  b = {format_decimal(b, 2)}"
    )
    with st.expander("Rumus BM25"):
        st.latex(
            r"\text{score}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot "
            r"\frac{f(t, D) \cdot (k_1 + 1)}{f(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}"
        )
        st.latex(r"\text{IDF}(t) = \ln\left(\frac{N - n(t) + 0.5}{n(t) + 0.5} + 1\right)")
        st.caption("Catatan: +1 pada IDF menjaga nilai IDF selalu non-negatif.")

    results = index.search(q_res.roots)
    top_score = results[0].score if results else 0.0
    if top_score <= 0:
        empty_state("Tidak ada dokumen yang cocok dengan kueri ini.")

    snippets = {
        name: _make_snippet(raw_texts.get(name, ""), q_res.roots)
        for name in all_corpus
    }
    section_header("Tabel ranking")
    result_list(results, snippets, top_score, index.n_docs, index.avgdl, k1, b)

    unique_terms = list(dict.fromkeys(q_res.roots))
    term_freqs = index.term_frequencies()

    section_header("Frekuensi kata dasar kueri per dokumen")
    matrix_rows = [
        {"Kata dasar": term, **{doc_id: term_freqs[doc_id][term] for doc_id in all_corpus}}
        for term in unique_terms
    ]
    st.dataframe(pd.DataFrame(matrix_rows), use_container_width=True, hide_index=True)

    section_header("Nilai IDF istilah kueri")
    idf_rows = [
        {"Istilah": row.term, "n(t)": row.n_t, "IDF": round(row.idf, 4)}
        for row in index.idf_table(unique_terms)
    ]
    st.dataframe(
        pd.DataFrame(idf_rows),
        use_container_width=True,
        hide_index=True,
        column_config={
            "n(t)": st.column_config.NumberColumn("n(t)", format="%d"),
            "IDF": st.column_config.NumberColumn("IDF", format="%.4f"),
        },
    )

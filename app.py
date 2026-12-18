"""Streamlit shell for Indonesian document retrieval (Arifin-Setiono + Okapi BM25)."""

from pathlib import Path

import streamlit as st

from modules.file_reader import FileInfo, ReadResult, list_files, read_file
from modules.preprocessor import (
    PipelineResult,
    load_dictionary,
    load_stopwords,
    run_pipeline,
)
from modules.stemmer_as import ArifinSetionoStemmer
from modules.ui_components import empty_state, inject_theme
from modules.ui_viz import (
    render_assessment, render_doc_switcher, render_lab_process, render_lab_stemmer, scope_banner,
)
from modules.ui_tabs import (
    render_documents,
    render_preprocessing_stemming,
    render_search,
)

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Temu balik dokumen", layout="wide")
inject_theme(BASE_DIR)


@st.cache_resource
def load_nlp_resources(base_dir: Path) -> tuple[frozenset[str], frozenset[str], ArifinSetionoStemmer]:
    data_dir = base_dir / "data"
    dictionary = load_dictionary(data_dir / "kamus_dasar.txt")
    stopwords = load_stopwords(data_dir / "stopwords.txt")
    stemmer = ArifinSetionoStemmer(dictionary)
    return dictionary, stopwords, stemmer


@st.cache_data(show_spinner=False)
def load_corpus_data(
    folder_str: str,
    file_sig: tuple[tuple[str, int, float], ...],
    _stopwords: frozenset[str],
    _stemmer: ArifinSetionoStemmer,
) -> tuple[dict[str, ReadResult], dict[str, str], dict[str, PipelineResult]]:
    folder = Path(folder_str)
    read_results: dict[str, ReadResult] = {}
    raw_texts: dict[str, str] = {}
    corpus: dict[str, PipelineResult] = {}

    for name, _, _ in file_sig:
        res = read_file(folder / name)
        read_results[name] = res
        if not res.error and res.text.strip():
            raw_texts[name] = res.text
            corpus[name] = run_pipeline(res.text, _stopwords, _stemmer)

    return read_results, raw_texts, corpus


def _resolve_folder(folder_input: str) -> Path:
    raw = folder_input.strip() or "data/dokumen_uji"
    path = Path(raw)
    return path if path.is_absolute() else (BASE_DIR / path)


def main() -> None:
    st.markdown(
        '<div style="padding:22px 26px;border-radius:16px;margin-bottom:8px;border:1px solid var(--border);'
        'background:radial-gradient(900px 220px at 0% 0%,rgba(140,155,255,.22),transparent),var(--surface)">'
        '<div style="font-size:30px;font-weight:700">Temu Balik Dokumen Indonesia</div>'
        '<div style="color:var(--text-muted);margin-top:4px">Stemming Arifin–Setiono · Okapi BM25 · '
        'setiap langkah algoritma bisa dilihat, dianimasikan, dan diuji sendiri oleh aplikasi</div></div>',
        unsafe_allow_html=True,
    )

    _, stopwords, stemmer = load_nlp_resources(BASE_DIR)

    with st.sidebar:
        folder_input = st.text_input("Folder dokumen", value="data/dokumen_uji")
        folder_path = _resolve_folder(folder_input)

        files: list[FileInfo] = list_files(folder_path) if folder_path.exists() and folder_path.is_dir() else []
        file_names = [f.name for f in files]

        uploaded = st.file_uploader(
            "Unggah dokumen",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )
        if uploaded and folder_path.exists() and folder_path.is_dir():
            processed = st.session_state.setdefault("uploaded_done", set())
            saved_any = False
            for up in uploaded:
                key = (str(folder_path), up.name, up.size)
                if key not in processed:
                    (folder_path / up.name).write_bytes(up.getbuffer())
                    processed.add(key)
                    saved_any = True
            if saved_any:
                st.rerun()

        with st.expander("Parameter BM25"):
            k1 = st.number_input("k1", min_value=0.0, value=1.5, step=0.1)
            b = st.number_input("b", min_value=0.0, max_value=1.0, value=0.75, step=0.05)

    if not folder_path.exists() or not folder_path.is_dir():
        empty_state("Folder tidak ditemukan. Periksa jalur folder di sidebar.")
        return

    if not files:
        empty_state("Belum ada dokumen. Tambahkan file PDF, DOCX, atau TXT ke folder ini.")
        return

    file_sig = tuple((f.name, f.size_bytes, f.mtime) for f in files)
    with st.spinner("Memproses dokumen…"):
        read_results, raw_texts, all_corpus = load_corpus_data(
            str(folder_path), file_sig, stopwords, stemmer
        )

    active_name = render_doc_switcher(files, read_results, all_corpus)
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Dokumen", "Preprocessing & Stemming", "Pencarian BM25",
        "🔬 Lab Stemmer", "🎬 Lab Proses", "✅ Penilaian Mandiri",
    ])

    with tab1:
        scope_banner("one", f"Menampilkan isi: {active_name}. Ganti lewat kartu dokumen di atas.")
        render_documents(files, read_results, active_name)

    with tab2:
        scope_banner("one", f"Pipeline dijalankan pada: {active_name}. Tabel ringkasan semua dokumen ada di bagian bawah.")
        raw_text = raw_texts.get(active_name, "") if active_name else ""
        pipeline_res = all_corpus.get(active_name) if active_name else None
        render_preprocessing_stemming(active_name, raw_text, pipeline_res, all_corpus, stemmer)

    with tab3:
        scope_banner("all", f"Indeks dibangun dari {len(all_corpus)} dokumen; dokumen aktif tidak memengaruhi peringkat.")
        render_search(all_corpus, raw_texts, stopwords, stemmer, float(k1), float(b))

    with tab4:
        scope_banner("free", "Ketik kata apa saja; stemmer memakai kamus, bukan dokumen tertentu.")
        render_lab_stemmer(stemmer)

    with tab5:
        scope_banner("all", f"Kueri dihitung terhadap seluruh {len(all_corpus)} dokumen di korpus.")
        render_lab_process(all_corpus, stopwords, stemmer, float(k1), float(b))

    with tab6:
        scope_banner("all", "Pengujian dijalankan pada seluruh dokumen yang dimuat.")
        render_assessment(stemmer, stopwords, files, read_results, all_corpus, float(k1), float(b))


if __name__ == "__main__":
    main()

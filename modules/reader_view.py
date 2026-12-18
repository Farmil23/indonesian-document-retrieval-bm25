"""Readable document viewer: page images, reflowed text, keyword highlight."""

import html
import re
from pathlib import Path

import pymupdf
import streamlit as st

from modules.file_reader import FileInfo, ReadResult

_SENT_END = re.compile(r"[.!?:;”\")]$")


def reflow_text(text: str) -> list[str]:
    """Turn hard-wrapped extracted text into readable paragraphs (pure function)."""
    text = text.replace("\r", "").replace("\xad", "")
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)  # re-join words split by a line-end hyphen
    paras: list[str] = []
    buf: list[str] = []
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            if buf:
                paras.append(" ".join(buf))
                buf = []
            continue
        # a short line after a finished sentence, or a bullet/number, starts a new paragraph
        starts_item = re.match(r"^(\d+[.)]|[•\-–▪●])\s", line) is not None
        if buf and (starts_item or (_SENT_END.search(buf[-1]) and line[0].isupper() and len(buf[-1]) < 60)):
            paras.append(" ".join(buf))
            buf = []
        buf.append(line)
    if buf:
        paras.append(" ".join(buf))
    return [re.sub(r"\s{2,}", " ", p) for p in paras]


def highlight(text: str, terms: list[str]) -> tuple[str, int]:
    """Escape text and wrap each search term in <mark>. Returns (html, hit_count)."""
    safe = html.escape(text)
    terms = [t for t in terms if t]
    if not terms:
        return safe, 0
    pattern = re.compile("(" + "|".join(re.escape(html.escape(t)) for t in terms) + ")", re.IGNORECASE)
    return pattern.subn(r"<mark>\1</mark>", safe)


@st.cache_data(show_spinner=False)
def pdf_pages(path_str: str, mtime: float) -> list[str]:
    with pymupdf.open(path_str) as doc:
        return [page.get_text() for page in doc]


@st.cache_data(show_spinner=False)
def render_page(path_str: str, mtime: float, page_no: int, zoom: float, terms: tuple[str, ...]) -> bytes:
    with pymupdf.open(path_str) as doc:
        page = doc[page_no]
        for term in terms:
            for rect in page.search_for(term):
                page.add_highlight_annot(rect)
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), annots=True).tobytes("png")


CSS = """<style>
.rd{background:#F6F1E7;color:#23201B;border-radius:12px;padding:26px 34px;max-height:620px;overflow:auto;
 font-family:Georgia,'Times New Roman',serif;line-height:1.85;box-shadow:0 2px 18px rgba(0,0,0,.35)}
.rd p{margin:0 0 1.05em;text-align:justify;hyphens:auto}.rd mark{background:#FFD866;padding:0 2px;border-radius:3px}
</style>"""


def _reading_card(paras: list[str], terms: list[str], size: int) -> int:
    body, hits = "", 0
    for p in paras:
        h, n = highlight(p, terms)
        body += f"<p>{h}</p>"
        hits += n
    st.markdown(CSS + f'<div class="rd" style="font-size:{size}px">{body or "<p><i>Halaman ini tidak memiliki teks.</i></p>"}</div>',
                unsafe_allow_html=True)
    return hits


def render_reader(info: FileInfo, res: ReadResult) -> None:
    """Reader with three modes; PDF gets a page-by-page view next to the original page image."""
    is_pdf = info.ext == ".pdf"
    modes = (["📖 Halaman PDF + teks rapi"] if is_pdf else []) + ["📝 Teks rapi", "🧾 Teks mentah"]
    c1, c2, c3 = st.columns([3, 2, 2])
    mode = c1.radio("Mode baca", modes, horizontal=True, label_visibility="collapsed")
    query = c2.text_input("Cari kata", placeholder="🔎 sorot kata di dokumen", label_visibility="collapsed")
    size = c3.slider("Ukuran huruf", 14, 24, 17, label_visibility="collapsed")
    terms = [t for t in re.split(r"\s+", query.strip()) if t]

    if mode.startswith("🧾"):
        st.text_area("Teks mentah", value=res.text, height=420, disabled=True, label_visibility="collapsed")
        return

    if mode.startswith("📖"):
        pages = pdf_pages(str(info.path), info.mtime)
        n = len(pages)
        hit_pages = [i + 1 for i, t in enumerate(pages) if terms and any(x.lower() in t.lower() for x in terms)]
        if "rd_page" not in st.session_state or st.session_state.get("rd_file") != info.name:
            st.session_state.update(rd_page=1, rd_file=info.name)
        b1, b2, b3, b4 = st.columns([1, 1, 2, 4])
        if b1.button("◀ Sebelumnya", disabled=st.session_state.rd_page <= 1, use_container_width=True):
            st.session_state.rd_page -= 1
        if b2.button("Berikutnya ▶", disabled=st.session_state.rd_page >= n, use_container_width=True):
            st.session_state.rd_page += 1
        page = b3.number_input("Halaman", 1, n, key="rd_page", label_visibility="collapsed")
        b4.caption(f"Halaman {page} dari {n}" + (f" · kata ditemukan di halaman: {', '.join(map(str, hit_pages)) or 'tidak ada'}" if terms else ""))
        left, right = st.columns(2)
        with left:
            st.caption("Tampilan asli halaman")
            st.image(render_page(str(info.path), info.mtime, page - 1, 1.6, tuple(terms)), use_container_width=True)
        with right:
            st.caption("Teks hasil ekstraksi (sudah dirapikan)")
            hits = _reading_card(reflow_text(pages[page - 1]), terms, size)
            if terms:
                st.caption(f"{hits} kemunculan di halaman ini")
        return

    paras = reflow_text(res.text)
    hits = _reading_card(paras, terms, size)
    st.caption(f"{len(paras)} paragraf" + (f" · {hits} kemunculan '{query}'" if terms else ""))
    st.download_button("⬇ Unduh teks rapi (.txt)", "\n\n".join(paras), file_name=f"{info.path.stem}_rapi.txt")

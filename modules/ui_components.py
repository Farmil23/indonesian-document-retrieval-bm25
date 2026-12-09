"""Reusable Streamlit UI components aligned with context/DESIGN_SYSTEMS.md."""

from collections import Counter
import html
from pathlib import Path
from typing import Iterable

import pandas as pd
import streamlit as st

from modules.bm25_engine import SearchResult, TermDetail
from modules.stemmer_as import StemResult

MAX_CHIPS = 500
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

_CHIP_TITLES = {
    "kept": "dipertahankan",
    "removed": "dihapus",
    "ok": "kata dasar",
    "changed": "diubah",
    "bad": "tidak ditemukan",
    "query": "kata kunci kueri",
}


def format_int(value: int) -> str:
    """Format an integer with Indonesian thousands separators."""
    return f"{value:,}".replace(",", ".")


def format_decimal(value: float, digits: int = 4) -> str:
    """Format a float with Indonesian decimal comma."""
    return f"{value:.{digits}f}".replace(".", ",")


def inject_theme(base_dir: Path | None = None) -> None:
    """Inject assets/theme.css into the Streamlit page."""
    root = base_dir or _PROJECT_ROOT
    css_path = root / "assets" / "theme.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def section_header(title: str, caption: str | None = None) -> None:
    """Render a section title with optional muted caption."""
    st.subheader(title)
    if caption:
        st.caption(caption)


def metric_row(items: list[tuple[str, int | str]]) -> None:
    """Render 3 to 5 metrics in equal columns with Indonesian number formatting."""
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        display = format_int(value) if isinstance(value, int) else value
        col.metric(label=label, value=display)


def funnel_strip(chars: int, tokens: int, kept: int, unique_roots: int) -> None:
    """Render a 4-stage pipeline count strip."""
    html_block = (
        '<div class="funnel-strip">'
        f'<span>Karakter <span class="funnel-num">{format_int(chars)}</span></span>'
        '<span>→</span>'
        f'<span>Token <span class="funnel-num">{format_int(tokens)}</span></span>'
        '<span>→</span>'
        f'<span>Setelah filtering <span class="funnel-num">{format_int(kept)}</span></span>'
        '<span>→</span>'
        f'<span>Kata dasar unik <span class="funnel-num">{format_int(unique_roots)}</span></span>'
        "</div>"
    )
    st.markdown(html_block, unsafe_allow_html=True)


def empty_state(message: str, kind: str = "info") -> None:
    """Render a bordered empty or error state box."""
    css_class = "state-box error" if kind == "error" else "state-box"
    safe_msg = html.escape(message)
    st.markdown(f'<div class="{css_class}">{safe_msg}</div>', unsafe_allow_html=True)


def _render_chip(item: object, state: str, count: int = 1) -> str:
    title = html.escape(_CHIP_TITLES.get(state, state))
    if state == "changed" and isinstance(item, StemResult):
        orig = html.escape(item.original)
        root = html.escape(item.root)
        return (
            f'<span class="chip changed" title="{title}">'
            f'<span class="from">{orig}</span> → {root}</span>'
        )
    text = item.original if isinstance(item, StemResult) else str(item)
    safe_text = html.escape(text)
    if state == "removed":
        suffix = f" ×{count}" if count > 1 else ""
        return f'<span class="chip removed" title="{title}">{safe_text}{suffix}</span>'
    if state == "bad":
        return f'<span class="chip bad" title="{title}">{safe_text}?</span>'
    css_state = state if state in {"ok", "query"} else ""
    cls = f"chip {css_state}".strip()
    return f'<span class="{cls}" title="{title}">{safe_text}</span>'


def token_chips(tokens: Iterable[object], state: str) -> None:
    """Render token chips inside .chip-box, capped at 500 chips."""
    token_list = list(tokens)
    total = len(token_list)
    if total == 0:
        empty_state("Belum ada token pada tahap ini.")
        return

    if state == "removed":
        counts = Counter(str(t) for t in token_list)
        items = list(counts.items())
        total_items = len(items)
        shown = items[:MAX_CHIPS]
        chips_html = "".join(_render_chip(tok, state, count=cnt) for tok, cnt in shown)
    else:
        total_items = total
        shown = token_list[:MAX_CHIPS]
        chips_html = "".join(_render_chip(tok, state) for tok in shown)

    st.markdown(f'<div class="chip-box">{chips_html}</div>', unsafe_allow_html=True)
    if total_items > MAX_CHIPS:
        st.caption(f"Menampilkan {MAX_CHIPS} dari {format_int(total_items)} token.")


def mixed_stem_chips(stems: list[StemResult]) -> None:
    """Render stemmed tokens with per-word state encoding (ok, changed, bad)."""
    if not stems:
        empty_state("Belum ada kata dasar pada dokumen ini.")
        return
    total = len(stems)
    shown = stems[:MAX_CHIPS]
    state_map = {
        "kata dasar": "ok",
        "diubah": "changed",
        "tidak ditemukan": "bad",
    }
    chips_html = "".join(
        _render_chip(stem, state_map.get(stem.status, "ok")) for stem in shown
    )
    st.markdown(f'<div class="chip-box">{chips_html}</div>', unsafe_allow_html=True)
    if total > MAX_CHIPS:
        st.caption(f"Menampilkan {MAX_CHIPS} dari {format_int(total)} token.")


def stem_table(stems: list[StemResult]) -> pd.DataFrame:
    """Build and render the unique-word stemming comparison table with filter."""
    if not stems:
        empty_state("Belum ada token untuk di-stemming.")
        return pd.DataFrame(
            columns=["Kata asal", "Kata dasar", "Status", "Frekuensi", "Langkah"]
        )

    counts = Counter(s.original for s in stems)
    unique_map: dict[str, StemResult] = {}
    for stem in stems:
        unique_map.setdefault(stem.original, stem)

    options = ["Semua", "Diubah", "Tidak ditemukan"]
    if hasattr(st, "segmented_control"):
        selected = st.segmented_control(
            "Filter status stemming",
            options,
            default="Semua",
            key="stem_status_filter",
        )
        if not selected:
            selected = "Semua"
    else:
        selected = st.radio(
            "Filter status stemming",
            options,
            horizontal=True,
            key="stem_status_filter",
        )

    rows = []
    for orig, stem in unique_map.items():
        if selected == "Diubah" and stem.status != "diubah":
            continue
        if selected == "Tidak ditemukan" and stem.status != "tidak ditemukan":
            continue
        rule_seq = " → ".join(step.rule for step in stem.steps)
        rows.append(
            {
                "Kata asal": stem.original,
                "Kata dasar": stem.root,
                "Status": stem.status,
                "Frekuensi": counts[orig],
                "Langkah": rule_seq,
                "Jejak": stem.trace_text(),
            }
        )

    df = pd.DataFrame(
        rows,
        columns=["Kata asal", "Kata dasar", "Status", "Frekuensi", "Langkah", "Jejak"],
    )
    if df.empty:
        empty_state("Tidak ada kata yang cocok dengan filter ini.")
    else:
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Frekuensi": st.column_config.NumberColumn("Frekuensi", format="%d"),
            },
        )
    return df


def calc_table(
    details: list[TermDetail],
    total_score: float,
    n_docs: int,
    avgdl: float,
    k1: float,
    b: float,
) -> None:
    """Render BM25 per-term calculation detail table and global parameters."""
    st.caption(
        f"N = {format_int(n_docs)}  |  avgdl = {format_decimal(avgdl, 2)}  |  "
        f"k1 = {format_decimal(k1, 2)}  |  b = {format_decimal(b, 2)}"
    )
    missing_terms = [d.term for d in details if d.n_t == 0]
    if missing_terms:
        st.markdown(
            "".join(_render_chip(term, "bad") for term in missing_terms),
            unsafe_allow_html=True,
        )
        st.caption("Istilah bertanda ? tidak ada di korpus (n(t) = 0).")

    rows = [
        {
            "Istilah": d.term,
            "n(t)": d.n_t,
            "IDF": round(d.idf, 4),
            "f(t,d)": d.tf,
            "|d|": d.doc_len,
            "avgdl": round(d.avgdl, 2),
            "Kontribusi": round(d.contribution, 4),
        }
        for d in details
    ]
    rows.append(
        {
            "Istilah": "Jumlah",
            "n(t)": None,
            "IDF": None,
            "f(t,d)": None,
            "|d|": None,
            "avgdl": None,
            "Kontribusi": round(total_score, 4),
        }
    )
    df = pd.DataFrame(rows)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "n(t)": st.column_config.NumberColumn("n(t)", format="%d"),
            "IDF": st.column_config.NumberColumn("IDF", format="%.4f"),
            "f(t,d)": st.column_config.NumberColumn("f(t,d)", format="%d"),
            "|d|": st.column_config.NumberColumn("|d|", format="%d"),
            "avgdl": st.column_config.NumberColumn("avgdl", format="%.2f"),
            "Kontribusi": st.column_config.NumberColumn("Kontribusi", format="%.4f"),
        },
    )


def result_list(
    results: list[SearchResult],
    snippets: dict[str, str],
    top_score: float,
    n_docs: int,
    avgdl: float,
    k1: float,
    b: float,
) -> None:
    """Render ranked table (Peringkat, Nama File, Skor BM25, Cuplikan) plus score bars."""
    ranking_rows = [
        {
            "Peringkat": idx,
            "Nama File": r.doc_id,
            "Skor BM25": round(r.score, 4),
            "Cuplikan": snippets.get(r.doc_id, "Tidak cocok") if r.score > 0 else "Tidak cocok",
        }
        for idx, r in enumerate(results, start=1)
    ]
    ranking_df = pd.DataFrame(ranking_rows)
    st.dataframe(
        ranking_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Peringkat": st.column_config.NumberColumn("Peringkat", format="%d"),
            "Skor BM25": st.column_config.NumberColumn("Skor BM25", format="%.4f"),
        },
    )

    positive = [r for r in results if r.score > 0]
    nomatch = [r for r in results if r.score <= 0]

    for idx, res in enumerate(positive, start=1):
        width = (res.score / top_score * 100.0) if top_score > 0 else 0.0
        safe_name = html.escape(res.doc_id)
        row_html = (
            '<div class="result-row">'
            f'<span class="rank">{idx}</span>'
            f'<span class="name" title="{safe_name}">{safe_name}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{width:.1f}%"></div></div>'
            f'<span class="score">{format_decimal(res.score, 4)}</span>'
            "</div>"
        )
        st.markdown(row_html, unsafe_allow_html=True)
        with st.expander(f"Lihat perhitungan — {res.doc_id}"):
            calc_table(res.details, res.score, n_docs, avgdl, k1, b)

    if nomatch:
        st.caption("Tidak cocok")
        for offset, res in enumerate(nomatch, start=len(positive) + 1):
            safe_name = html.escape(res.doc_id)
            row_html = (
                '<div class="result-row nomatch">'
                f'<span class="rank">{offset}</span>'
                f'<span class="name" title="{safe_name}">{safe_name}</span>'
                '<div class="bar-track"><div class="bar-fill" style="width:0%"></div></div>'
                f'<span class="score">{format_decimal(0.0, 4)}</span>'
                "</div>"
            )
            st.markdown(row_html, unsafe_allow_html=True)

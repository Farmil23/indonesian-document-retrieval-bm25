from pathlib import Path

import docx
import pymupdf

from modules.file_reader import list_files, read_file


def test_list_files_filters_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("halo", encoding="utf-8")
    (tmp_path / "A.PDF").write_bytes(b"")
    (tmp_path / "skip.csv").write_text("a,b", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "inner.txt").write_text("x", encoding="utf-8")

    files = list_files(tmp_path)
    assert [f.name for f in files] == ["A.PDF", "b.txt"]
    assert files[0].ext == ".pdf"


def test_read_txt_with_encodings(tmp_path: Path) -> None:
    utf8_file = tmp_path / "utf8.txt"
    utf8_file.write_text("Halo dunia", encoding="utf-8")
    res = read_file(utf8_file)
    assert res.error is None
    assert res.text == "Halo dunia"
    assert res.pages is None

    latin_file = tmp_path / "latin.txt"
    latin_file.write_bytes("café".encode("latin-1"))
    res_latin = read_file(latin_file)
    assert res_latin.error is None
    assert "caf" in res_latin.text


def test_read_pdf_and_scanned_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Sistem temu balik dokumen")
    doc.save(pdf_path)
    doc.close()

    res = read_file(pdf_path)
    assert res.error is None
    assert res.pages == 1
    assert "Sistem temu balik dokumen" in res.text

    empty_pdf = tmp_path / "scanned.pdf"
    doc2 = pymupdf.open()
    doc2.new_page()
    doc2.save(empty_pdf)
    doc2.close()

    res_empty = read_file(empty_pdf)
    assert res_empty.pages == 1
    assert res_empty.error == "PDF ini tidak berisi teks yang bisa dibaca (kemungkinan hasil pindai)."


def test_read_docx(tmp_path: Path) -> None:
    docx_path = tmp_path / "sample.docx"
    document = docx.Document()
    document.add_paragraph("Pengujian membaca berkas docx.")
    document.save(docx_path)

    res = read_file(docx_path)
    assert res.error is None
    assert "Pengujian membaca berkas docx." in res.text


def test_read_legacy_doc_and_corrupt_file(tmp_path: Path) -> None:
    doc_path = tmp_path / "lama.doc"
    doc_path.write_bytes(b"fake")
    res_doc = read_file(doc_path)
    assert res_doc.error == "File .doc lama tidak bisa dibaca di sini. Simpan ulang sebagai .docx."

    corrupt_pdf = tmp_path / "rusak.pdf"
    corrupt_pdf.write_bytes(b"not a pdf")
    res_corrupt = read_file(corrupt_pdf)
    assert res_corrupt.error == "File tidak dapat dibaca: rusak.pdf."

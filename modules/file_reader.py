from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import re

import docx2txt
import pymupdf

# Lokasi data internal proyek
BASE_DIR = Path(__file__).resolve().parent.parent
FOLDER_DOKUMEN = str(BASE_DIR / "data" / "dokumen_uji")
FILE_STOPWORDS = str(BASE_DIR / "data" / "stopwords.txt")

SUPPORTED_EXTENSIONS = (".pdf", ".doc", ".docx", ".txt")


@dataclass(frozen=True)
class FileInfo:
    name: str
    path: Path
    ext: str
    size_bytes: int
    size_kb: float
    mtime: float


@dataclass(frozen=True)
class ReadResult:
    text: str
    pages: int | None
    error: str | None


def list_files(folder: Path) -> list[FileInfo]:
    """List supported document files in a folder (non-recursive)."""
    if not folder.exists() or not folder.is_dir():
        return []
    files: list[FileInfo] = []
    for entry in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file():
            continue
        ext = entry.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue
        stat = entry.stat()
        files.append(
            FileInfo(
                name=entry.name,
                path=entry,
                ext=ext,
                size_bytes=stat.st_size,
                size_kb=round(stat.st_size / 1024, 2),
                mtime=stat.st_mtime,
            )
        )
    return files


def _read_txt(path: Path) -> ReadResult:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = path.read_text(encoding=encoding)
            return ReadResult(text=text, pages=None, error=None)
        except UnicodeDecodeError:
            continue
    return ReadResult(text="", pages=None, error=f"File tidak dapat dibaca: {path.name}.")


def _read_pdf(path: Path) -> ReadResult:
    with pymupdf.open(path) as doc:
        pages = len(doc)
        text = "\n".join(page.get_text() for page in doc)
    if not text.strip():
        return ReadResult(
            text="",
            pages=pages,
            error="PDF ini tidak berisi teks yang bisa dibaca (kemungkinan hasil pindai).",
        )
    return ReadResult(text=text, pages=pages, error=None)


def _read_docx(path: Path) -> ReadResult:
    text = docx2txt.process(str(path)) or ""
    return ReadResult(text=text, pages=None, error=None)


def read_file(path: Path) -> ReadResult:
    """Read a supported document and return extracted text or a user-facing error."""
    ext = path.suffix.lower()
    if ext == ".doc":
        return ReadResult(
            text="",
            pages=None,
            error="File .doc lama tidak bisa dibaca di sini. Simpan ulang sebagai .docx.",
        )
    try:
        if ext == ".txt":
            return _read_txt(path)
        if ext == ".pdf":
            return _read_pdf(path)
        if ext == ".docx":
            return _read_docx(path)
        return ReadResult(text="", pages=None, error=f"File tidak dapat dibaca: {path.name}.")
    except PermissionError:
        return ReadResult(text="", pages=None, error=f"File tidak dapat dibaca: {path.name}.")
    except Exception:
        return ReadResult(text="", pages=None, error=f"File tidak dapat dibaca: {path.name}.")


def load_stopwords() -> set[str]:
    with open(FILE_STOPWORDS, encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def load_documents(file_path: str, ext: str) -> str:
    result = read_file(Path(file_path))
    if result.error and not result.text:
        return ""
    return result.text


def preprocessing_and_count(text: str) -> Counter[str]:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

    stemmer = StemmerFactory().create_stemmer()
    stopwords = load_stopwords()

    text = re.sub(r"[^a-z\s]", " ", text.lower())
    tokens = text.split()
    tokens = [t for t in tokens if t not in stopwords]
    tokens = [stemmer.stem(t) for t in tokens]
    return Counter(tokens)


def process_directory(folder_path: str = FOLDER_DOKUMEN) -> None:
    if not os.path.exists(folder_path):
        print("Directory Tidak Ditemukan:", folder_path)
        return

    supported_extensions = [".pdf", ".txt", ".docx"]

    for filename in sorted(os.listdir(folder_path)):
        file_path = os.path.join(folder_path, filename)

        if not os.path.isfile(file_path):
            continue

        _, ext = os.path.splitext(filename)
        ext = ext.lower()

        if ext not in supported_extensions:
            print(f"[SKIP] {filename} -> Ekstensi '{ext}' tidak didukung\n")
            continue

        print("=" * 60)
        print(f"Nama File       : {filename}")
        print(f"Jenis Ekstensi  : {ext}")

        try:
            raw_text = load_documents(file_path, ext)
            term_counts = preprocessing_and_count(raw_text)

            print(f"Total Kata Unik : {len(term_counts)}")
            print(f"Daftar Term     : {list(term_counts.keys())}")
            print("Jumlah Kemunculan per Term:")
            for term, count in term_counts.most_common():
                print(f"  - {term}: {count}")

        except Exception as e:
            print(f"[ERROR] Gagal membaca {filename}: {e}\n")


if __name__ == "__main__":
    process_directory()

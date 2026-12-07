import os
import re
from collections import Counter
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# Lokasi data internal proyek
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER_DOKUMEN = os.path.join(BASE_DIR, "data", "dokumen_uji")
FILE_STOPWORDS = os.path.join(BASE_DIR, "data", "stopwords.txt")

stemmer = StemmerFactory().create_stemmer()


def load_stopwords():
    with open(FILE_STOPWORDS, encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def load_documents(file_path, ext):
    if ext == ".pdf":
        loader = PyMuPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        return ""

    documents = loader.load()
    return "\n".join(doc.page_content for doc in documents)


def preprocessing_and_count(text):
    stopwords = load_stopwords()

    # case folding + buang selain huruf
    text = re.sub(r"[^a-z\s]", " ", text.lower())

    # tokenizing
    tokens = text.split()

    # filtering stopword
    tokens = [t for t in tokens if t not in stopwords]

    # stemming
    tokens = [stemmer.stem(t) for t in tokens]

    return Counter(tokens)


def process_directory(folder_path=FOLDER_DOKUMEN):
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
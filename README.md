# Proyek Akhir Temu Balik Informasi (Arifin-Setiono + Okapi BM25)

Jalankan: pip install -r requirements.txt, lalu: streamlit run app.py

Struktur:
- app.py     -> UI Streamlit (3 tab)
- modules/   -> file_reader, preprocessor, stemmer_as, bm25_engine
- data/      -> kamus_dasar.txt, stopwords.txt, dokumen_uji/
- docs/      -> makalah_tb.docx, hitungan_manual.xlsx

## Tab visualisasi & penilaian mandiri
- **Lab Stemmer**: animasi tahap cek kamus -> awalan 1 -> awalan 2 -> akhiran, lengkap dengan semua kandidat.
- **Lab Proses**: kueri mentah -> folding -> token -> filter -> stemming -> IDF -> skor per term -> ranking.
- **Penilaian Mandiri**: aplikasi menguji dirinya sendiri (19 kata uji stemmer, aturan preprocessing, BM25 vs hitungan manual & implementasi pembanding) dan memberi nilai.
- **Pembaca dokumen** (tab Dokumen): mode halaman PDF asli + teks rapi, teks rapi (paragraf tersusun ulang), dan teks mentah; ada pencarian dengan sorotan kata, ukuran huruf, dan unduh teks rapi (`modules/reader_view.py`).
- **Dokumen aktif**: dipilih lewat kartu di atas tab (bukan sidebar). Banner di tiap tab menandai apakah tab itu mengikuti dokumen aktif atau memakai semua dokumen.
- **Skala**: untuk > 8 dokumen pemilih dokumen aktif berubah menjadi dropdown yang bisa dicari + tombol ◀ ▶; rincian BM25 dan daftar hasil dibatasi dan bisa ditambah (uji dengan 100 dokumen).
- Logika ada di `modules/algo_viz.py` (tanpa Streamlit), tampilan di `modules/ui_viz.py`.

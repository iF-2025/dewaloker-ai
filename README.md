# Dewaloker AI

FastAPI mengekstrak posisi, perusahaan, lokasi, persyaratan, tenggat, dan cara melamar dari teks Indonesia atau poster. Setiap nilai yang terisi memiliki cuplikan sumber. Tanggal lengkap dinormalkan ke YYYY-MM-DD dan bagian tanpa bukti dikembalikan dalam keadaan kosong.

## Menjalankan

Gunakan Python 3.12, uv, dan Tesseract dengan data bahasa Indonesia (ind) dan Inggris (eng). Image Docker memasang OCR dan data bahasanya. Untuk pemasangan lokal, TESSERACT_CMD dapat menunjuk ke path executable jika belum ada di PATH.

```sh
uv sync --frozen --dev
uv run uvicorn dewaloker_ai.main:app --reload --host 127.0.0.1 --port 8000
```

POST /api/v1/extract menerima JSON dengan properti text, body image/jpeg, atau body image/png. Batas input 10.000 karakter untuk teks dan 5 MB untuk poster. Layanan mencoba ulang pembacaan OCR satu kali dengan segmentasi halaman berbeda. Endpoint kesehatan tersedia, dan /docs aktif pada lingkungan pengembangan.

## Pelatihan dan evaluasi

Segmen dilabeli pada satu dari enam kolom atau other. Normalisasi mengubah huruf menjadi lowercase, merapikan spasi, dan mengganti URL, email, serta tanggal lengkap dengan token. Dua pengklasifikasi regresi logistik membandingkan fitur TF-IDF unigram/bigram kata dengan kombinasi fitur kata dan n-gram karakter. Aturan menangani penanda kolom dan format yang eksplisit. Baseline hanya memakai aturan.

Data sintetis berlabel tersedia pada src/dewaloker_ai/development.json dan evaluation/final.json. Tiap bagian terdiri dari lima teks dan lima poster yang dirender ulang dari label sumber. Tiga pasangan duplikasi berada dalam bagian yang sama. Hanya sepuluh materi pengembangan yang dilatih. Konfigurasi dipilih lewat leave-group-out pada data pengembangan. Kedua model seri pada 55/56, dan konfigurasi gabungan dipilih menurut aturan seri yang ditetapkan untuk kandidat tersebut.

| Pendekatan | Pengembangan, leave-group-out | Uji akhir, termasuk OCR | Kolom kosong terdeteksi pada uji akhir |
| --- | --- | --- | --- |
| Aturan | 55/56 | 55/56 | 4/4 |
| TF-IDF kata | 55/56 | 55/56 | 4/4 |
| TF-IDF kata dan karakter | 55/56 | 56/56 | 4/4 |

Hasil hanya mencerminkan materi sintetis yang mudah dibaca. Baseline dan model kata melewatkan satu persyaratan tanpa judul eksplisit pada uji akhir. Materi berizin, waktu koreksi manual, penghematan waktu, dan hasil uji penerimaan bersama PIC belum tersedia.

```sh
uv run python evaluation/benchmark.py --ocr --report evaluation-report.json --export-model model-ekstraksi.joblib
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

Laporan JSON berisi presisi, recall, F1, serta daftar kolom yang berbeda dari acuan per materi. Ringkasan 20 materi juga tersedia dan mencakup materi pelatihan. Berkas model yang diekspor memakai versi scikit-learn di uv.lock.

## Analisis CV

POST /api/v1/review-cv menerima body PDF teks, DOCX, atau TXT hingga 5 MB. Model TF-IDF membandingkan keterampilan yang terbaca dengan delapan profil bidang kerja. Respons berisi struktur yang terdeteksi, keterampilan, bidang relevan, dan saran. File diproses sementara di memori. Layanan FastAPI berada di jaringan internal, dan API Go memeriksa sesi pengguna sebelum meneruskan unggahan.

## Ringkasan generatif

POST /api/v1/refine merapikan persyaratan dan cara melamar lewat model bahasa pada API yang kompatibel dengan OpenAI. Fitur mati secara bawaan (GENERATIVE_ENABLED=false) dan alur ekstraksi tidak bergantung padanya. Atur GENERATIVE_API_URL, GENERATIVE_API_KEY, dan GENERATIVE_MODEL untuk menyalakannya. Hanya satu permintaan aktif, dengan timeout 30 detik dan satu percobaan ulang untuk timeout atau galat server. Kuota habis (429) tidak diulang. Baris perintah palsu dibuang sebelum dikirim, keluaran harus sesuai skema, dan angka, email, tautan, serta sebagian besar kata harus ada pada teks sumber, jika tidak hasil ditolak (502). Hasilnya hanya saran. Layanan tidak mengubah kolom hasil ekstraksi. Galat: 503 generative_disabled, generative_busy, atau generative_unavailable; 502 generative_invalid_output.

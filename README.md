# AgriBot — Asisten AI Pertanian Berbasis NLP

AgriBot merupakan prototype Conversational AI Agent berbasis Natural Language Processing (NLP) untuk membantu pengguna memahami gejala tanaman, kekurangan unsur hara, kondisi tanah, dan pengelolaan pemupukan.

Proyek ini menggunakan pendekatan Retrieval-Augmented Generation (RAG), yaitu menggabungkan pencarian informasi dari dokumen pertanian dengan model AI generatif untuk menghasilkan jawaban berdasarkan referensi.

## Tujuan Proyek

1. Membantu pengguna memperoleh informasi mengenai gejala dan kekurangan unsur hara tanaman.
2. Menyediakan informasi pertanian berdasarkan dokumen referensi.
3. Menampilkan sumber dan halaman dokumen yang digunakan dalam jawaban.
4. Mengurangi risiko jawaban AI yang tidak memiliki landasan referensi.
5. Menerapkan NLP dan Generative AI dalam bidang pertanian.

## Fitur Utama

- Antarmuka percakapan menggunakan Streamlit.
- Pencarian informasi menggunakan RAG.
- Penyimpanan dan pencarian dokumen menggunakan ChromaDB.
- Embedding multilingual menggunakan Sentence Transformers.
- Generasi jawaban menggunakan Google Gemini.
- Penampilan referensi, nama dokumen, dan halaman sumber.
- Pembatasan jawaban berdasarkan referensi dan cakupan pertanian.

## Teknologi

| Komponen | Teknologi |
|---|---|
| Bahasa pemrograman | Python |
| Antarmuka | Streamlit |
| Model generatif | Google Gemini |
| Framework RAG | LangChain |
| Vector database | ChromaDB |
| Embedding | paraphrase-multilingual-MiniLM-L12-v2 |
| Pemrosesan PDF | PyPDF |

## Arsitektur Sistem

1. Pengguna memasukkan pertanyaan melalui antarmuka percakapan.
2. Sistem memproses pertanyaan dan mencari informasi pada basis pengetahuan.
3. ChromaDB mengambil potongan dokumen yang relevan.
4. Sistem menyusun konteks berdasarkan hasil pencarian.
5. Pertanyaan dan konteks dikirim kepada Google Gemini.
6. Model generatif menyusun jawaban berdasarkan referensi.
7. Aplikasi menampilkan jawaban beserta sumber referensinya.

Jika pertanyaan berada di luar cakupan pertanian atau referensi tidak mencukupi, sistem diarahkan untuk membatasi atau menolak jawaban.

## Basis Pengetahuan

Prototype ini menggunakan empat dokumen referensi pertanian yang mencakup:

- Teknologi pemupukan ramah lingkungan.
- Analisis kimia tanah, tanaman, air, dan pupuk.
- Panduan lapang kekahatan unsur hara, hama, dan penyakit tanaman kedelai.
- Unsur hara bagi tanaman kedelai dan pengelolaannya.

Database vektor yang telah dibangun tersedia pada direktori `vector_db_pertanian/`.

Dokumen PDF sumber tidak disertakan dalam repository. Pengguna yang ingin membangun ulang database perlu menyediakan dokumen sumber yang sesuai dan memiliki izin penggunaan.

## Struktur Proyek

```text
AgriBot-NLP/
├── app.py
├── ingest.py
├── requirements.txt
├── .gitignore
├── README.md
├── src/
│   ├── document_loader.py
│   ├── fikih_generator.py
│   └── rag_pipeline.py
├── data/
│   └── pertanian/
│       └── (dokumen PDF sumber, tidak disertakan)
└── vector_db_pertanian/
    └── (database ChromaDB)
```

## Persyaratan

- Python 3.10 atau lebih baru.
- Google Gemini API Key.
- Database ChromaDB AgriBot.

## Instalasi

1. Clone repository:

```bash
git clone https://github.com/ShandyMY/AgriBot-NLP.git
cd AgriBot-NLP
```

2. Buat virtual environment:

```bash
python -m venv .venv
```

3. Aktifkan environment di Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

4. Instal dependensi:

```bash
pip install -r requirements.txt
```

5. Buat file `.env` pada direktori utama:

```env
GEMINI_API_KEY=masukkan_api_key_anda
```

6. Jalankan aplikasi:

```bash
python -m streamlit run app.py
```

## Membangun Ulang Database

Jika ingin membangun ulang database, letakkan dokumen PDF pertanian yang diperlukan di `data/pertanian/`, kemudian jalankan:

```bash
python ingest.py
```

## Batasan Sistem

- Jawaban bergantung pada dokumen referensi yang tersedia.
- Hasil analisis bukan diagnosis pasti kondisi tanaman.
- Rekomendasi pemupukan perlu disesuaikan dengan kondisi lapangan.
- Sistem dapat membatasi jawaban untuk pertanyaan di luar bidang pertanian.

## Status Proyek

AgriBot merupakan prototype akademik untuk penerapan NLP, Retrieval-Augmented Generation, dan Generative AI dalam bidang pertanian.


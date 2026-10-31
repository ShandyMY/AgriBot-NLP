
import os

from dotenv import load_dotenv
from google import genai


# ==========================================
# KONFIGURASI GEMINI
# ==========================================

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"


def generate_agri_response(
    user_message,
    intent,
    confidence=None,
    diagnosis=None,
    entities=None
):
    """
    Menghasilkan respons AgriBot menggunakan Gemini.

    IndoBERT:
    - Intent Classification
    - Named Entity Recognition

    Knowledge Base:
    - Analisis awal gejala tanaman

    Gemini:
    - Menyusun jawaban
    - Memberikan penjelasan
    - Menghasilkan pertanyaan lanjutan
    """

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return (
            "Gemini API belum dikonfigurasi. "
            "Periksa API key pada file .env."
        )

    try:

        client = genai.Client(api_key=api_key)

        # Informasi hasil Knowledge Base
        diagnosis_context = diagnosis or {
            "nutrient": "Tidak ada",
            "recommendation": "Tidak ada"
        }

        # Informasi hasil NER
        entity_context = entities or []

        confidence_text = (
            f"{confidence:.2%}"
            if confidence is not None
            else "Tidak tersedia"
        )

        # ==================================
        # INSTRUKSI SISTEM
        # ==================================

        system_instruction = """
Kamu adalah AgriBot, asisten pertanian berbasis
Artificial Intelligence yang menggunakan bahasa Indonesia.

Tugas utama:
1. Membantu pengguna memahami gejala tanaman.
2. Menjelaskan kemungkinan penyebab gejala.
3. Memberikan rekomendasi perawatan awal.
4. Mengajukan pertanyaan lanjutan jika informasi belum cukup.
5. Menjawab pertanyaan mengenai pemupukan dan perawatan tanaman.

Aturan penting:

- Gunakan hasil IndoBERT dan Knowledge Base sebagai konteks.
- Jangan mengubah hasil klasifikasi intent.
- Jangan mengarang hasil ekstraksi entitas.
- Jangan menyatakan kekurangan unsur hara sebagai diagnosis pasti.
- Jika Knowledge Base menyatakan "Belum dapat ditentukan",
  jangan memaksakan satu jenis unsur hara.
- Jangan memberikan dosis pupuk secara pasti tanpa informasi
  tanaman, umur tanaman, luas lahan, dan kondisi tanah.
- Jangan menyarankan penggunaan pupuk secara berlebihan.
- Jangan mengklaim bahwa tanaman terkena penyakit tertentu
  tanpa bukti yang memadai.
- Jika informasi kurang, ajukan maksimal tiga pertanyaan
  yang paling relevan.
- Gunakan bahasa Indonesia yang mudah dipahami.
- Berikan jawaban terstruktur dan tidak terlalu panjang.
- Jangan menyebutkan confidence score kepada pengguna
  kecuali pengguna memintanya.
"""

        # ==================================
        # KONTEKS PENGGUNA
        # ==================================

        prompt = f"""
Pesan pengguna:
{user_message}

Intent hasil IndoBERT:
{intent}

Confidence Intent Classification:
{confidence_text}

Entitas hasil NER IndoBERT:
{entity_context}

Hasil analisis Knowledge Base:
{diagnosis_context}

Berdasarkan informasi tersebut, buat respons AgriBot
yang relevan dengan pertanyaan pengguna.

Jika pertanyaan merupakan diagnosis tanaman:
- Jelaskan kemungkinan penyebab berdasarkan hasil Knowledge Base.
- Gunakan informasi tanaman, bagian, gejala, dan warna.
- Jika informasi belum cukup, ajukan pertanyaan lanjutan.

Jika pertanyaan mengenai dosis atau jadwal pemupukan:
- Jelaskan informasi yang diperlukan sebelum memberikan saran.
- Jangan mengarang angka dosis atau jadwal.

Jika pengguna menyapa:
- Berikan sapaan yang ramah.

Jawab secara alami seperti asisten pertanian profesional.
"""

        # ==================================
        # GENERATE RESPONSE
        # ==================================

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "system_instruction": system_instruction,
                "temperature": 0.4,
                "max_output_tokens": 600
            }
        )

        if response.text:
            return response.text.strip()

        return (
            "Maaf, saya belum dapat menghasilkan jawaban. "
            "Silakan coba kembali."
        )

    except Exception as e:

        return (
            "Terjadi kendala saat menghubungi Generative AI.\n\n"
            f"Detail error: {str(e)}"
        )

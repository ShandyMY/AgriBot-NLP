import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "API KEY tidak ditemukan. Periksa file .env"
    )

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=(
        "Kamu adalah AgriBot, asisten pertanian. "
        "Jelaskan secara singkat mengapa daun cabai "
        "bisa menguning dan berikan dua pertanyaan "
        "untuk membantu analisis."
    )
)

print("=== TEST GENERATIVE AI AGRIBOT ===")
print(response.text)

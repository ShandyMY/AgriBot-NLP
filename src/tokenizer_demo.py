
from transformers import AutoTokenizer

MODEL_NAME = "indobenchmark/indobert-base-p1"

# Memuat tokenizer IndoBERT
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Kalimat contoh AgriBot
sentence = "Daun cabai saya menguning dan ujungnya kering."

# Tokenisasi
tokens = tokenizer.tokenize(sentence)

# Mengubah token menjadi ID
token_ids = tokenizer.convert_tokens_to_ids(tokens)

# Encoding lengkap dengan special tokens
encoded = tokenizer(
    sentence,
    return_tensors="pt"
)

print("=" * 60)
print("DEMONSTRASI TOKENISASI WORDPIECE INDOBERT")
print("=" * 60)

print("\nKalimat asli:")
print(sentence)

print("\nHasil tokenisasi WordPiece:")
print(tokens)

print("\nToken dan Token ID:")
for token, token_id in zip(tokens, token_ids):
    print(f"{token:<20} -> {token_id}")

print("\nToken lengkap dengan special tokens:")
print(tokenizer.convert_ids_to_tokens(
    encoded["input_ids"][0].tolist()
))

print("\nInput IDs:")
print(encoded["input_ids"].tolist())

print("\nAttention Mask:")
print(encoded["attention_mask"].tolist())

print("\nPenjelasan:")
print("[CLS] digunakan sebagai token awal.")
print("[SEP] digunakan sebagai token pemisah/akhir.")
print("Setiap token diubah menjadi angka (Token ID).")
print("Angka tersebut menjadi masukan bagi model IndoBERT.")

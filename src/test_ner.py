
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch

MODEL_PATH = "models/ner_model"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    use_fast=True
)

model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH)
model.eval()

id2label = model.config.id2label

test_sentences = [
    "Daun tua cabai menguning dari bawah",
    "Tulang daun cabai tetap hijau",
    "Daun jagung mengering pada bagian tepi",
    "Batang tomat berubah menjadi hitam",
    "Akar padi terlihat cokelat",
    "Buah tomat memiliki bercak putih"
]

print("=" * 60)
print("PENGUJIAN MODEL NER AGRIBOT")
print("=" * 60)

for sentence in test_sentences:
    words = sentence.split()

    encoding = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True
    )

    with torch.no_grad():
        outputs = model(**encoding)

    predictions = torch.argmax(
        outputs.logits,
        dim=2
    )[0].tolist()

    word_ids = encoding.word_ids(batch_index=0)

    print(f"\nKalimat: {sentence}")
    print("Hasil prediksi:")

    previous_word_id = None

    for token_id, word_id in zip(predictions, word_ids):
        if word_id is None or word_id == previous_word_id:
            continue

        word = words[word_id]
        label = id2label[token_id]

        print(f"{word:<15} -> {label}")

        previous_word_id = word_id

print("\nPengujian selesai.")

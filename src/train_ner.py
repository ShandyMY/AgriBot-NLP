
import pandas as pd
import json
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    Trainer,
    TrainingArguments
)

# ==========================================
# 1. KONFIGURASI MODEL
# ==========================================

MODEL_NAME = "indobenchmark/indobert-base-p1"

DATASET_PATH = "dataset/ner_dataset.csv"

MODEL_OUTPUT = "models/ner_model"

print("=" * 60)
print("AGRIBOT - FINE TUNING INDOBERT NER")
print("=" * 60)

# ==========================================
# 2. MEMBACA DATASET
# ==========================================

df = pd.read_csv(DATASET_PATH)

print("\nDataset:")
print(df)

# Mengubah kalimat dan tag menjadi list
sentences = [
    str(text).split()
    for text in df["tokens"]
]

tags_list = [
    str(tags).split()
    for tags in df["tags"]
]

# Memastikan jumlah kata dan label sama
for i, (words, tags) in enumerate(zip(sentences, tags_list)):
    if len(words) != len(tags):
        raise ValueError(
            f"Jumlah token dan tag tidak sama pada baris {i + 1}: "
            f"{len(words)} kata, {len(tags)} tag"
        )

# ==========================================
# 3. MEMBUAT LABEL BIO
# ==========================================

unique_tags = sorted({
    tag
    for tags in tags_list
    for tag in tags
})

label2id = {
    label: idx
    for idx, label in enumerate(unique_tags)
}

id2label = {
    idx: label
    for label, idx in label2id.items()
}

print("\nDaftar label:")
print(label2id)

# ==========================================
# 4. MEMUAT TOKENIZER INDOBERT
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True
)

if not tokenizer.is_fast:
    raise ValueError("Fast tokenizer diperlukan untuk word_ids().")

# ==========================================
# 5. TOKENISASI DAN ALIGNMENT LABEL
# ==========================================

class NERDataset(torch.utils.data.Dataset):

    def __init__(self, sentences, tags_list):

        self.data = []

        for words, tags in zip(sentences, tags_list):

            # Tokenisasi WordPiece
            encoding = tokenizer(
                words,
                is_split_into_words=True,
                truncation=True,
                padding="max_length",
                max_length=64
            )

            word_ids = encoding.word_ids()

            aligned_labels = []
            previous_word_id = None

            for word_id in word_ids:

                if word_id is None:
                    aligned_labels.append(-100)

                elif word_id != previous_word_id:
                    aligned_labels.append(
                        label2id[tags[word_id]]
                    )

                else:
                    # Subword lanjutan tidak dihitung loss-nya
                    aligned_labels.append(-100)

                previous_word_id = word_id

            item = {
                key: torch.tensor(value, dtype=torch.long)
                for key, value in encoding.items()
            }

            item["labels"] = torch.tensor(
                aligned_labels,
                dtype=torch.long
            )

            self.data.append(item)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


train_dataset = NERDataset(sentences, tags_list)

print("\nJumlah data training:", len(train_dataset))

# ==========================================
# 6. MEMUAT MODEL INDOBERT NER
# ==========================================

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(unique_tags),
    id2label=id2label,
    label2id=label2id
)

# ==========================================
# 7. KONFIGURASI TRAINING
# ==========================================

training_args = TrainingArguments(
    output_dir="models/ner_training",

    learning_rate=2e-5,

    per_device_train_batch_size=2,

    num_train_epochs=20,

    weight_decay=0.01,

    logging_steps=1,

    save_strategy="no",

    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset
)

# ==========================================
# 8. FINE-TUNING
# ==========================================

print("\nMemulai fine-tuning IndoBERT NER...")

trainer.train()

# ==========================================
# 9. MENYIMPAN MODEL
# ==========================================

model.save_pretrained(MODEL_OUTPUT)

tokenizer.save_pretrained(MODEL_OUTPUT)

with open(
    f"{MODEL_OUTPUT}/labels.json",
    "w"
) as file:

    json.dump(
        {
            "label2id": label2id,
            "id2label": id2label
        },
        file,
        indent=4
    )

print("\nModel berhasil disimpan!")
print("Lokasi:", MODEL_OUTPUT)

# ==========================================
# 10. DEMONSTRASI PREDIKSI NER
# ==========================================

print("\n" + "=" * 60)
print("PENGUJIAN PREDIKSI NER")
print("=" * 60)

test_sentence = "Daun cabai menguning"

words = test_sentence.split()

encoding = tokenizer(
    words,
    is_split_into_words=True,
    return_tensors="pt",
    truncation=True
)

model.eval()

with torch.no_grad():

    outputs = model(**encoding)

predictions = torch.argmax(
    outputs.logits,
    dim=-1
)[0].tolist()

word_ids = encoding.word_ids()

previous_word_id = None

print("\nKalimat:", test_sentence)
print("\nHasil prediksi:")

for token_id, word_id in enumerate(word_ids):

    if word_id is None:
        continue

    if word_id != previous_word_id:

        predicted_label = id2label[
            predictions[token_id]
        ]

        print(
            f"{words[word_id]:15s} -> {predicted_label}"
        )

    previous_word_id = word_id

print("\nSelesai.")

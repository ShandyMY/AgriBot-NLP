
import pandas as pd
import numpy as np
import torch

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

MODEL_NAME = "indobenchmark/indobert-base-p1"

# Membaca dataset
df = pd.read_csv("dataset/intent_dataset.csv")

# Mengubah label menjadi angka
encoder = LabelEncoder()
df["label"] = encoder.fit_transform(df["intent"])

print("Daftar intent:")
print(list(encoder.classes_))

# Membagi data
train_text, test_text, train_label, test_label = train_test_split(
    df["text"].tolist(),
    df["label"].tolist(),
    test_size=0.25,
    random_state=42,
    stratify=df["label"]
)

# Memuat tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

train_enc = tokenizer(
    train_text,
    truncation=True,
    padding="max_length",
    max_length=64
)

test_enc = tokenizer(
    test_text,
    truncation=True,
    padding="max_length",
    max_length=64
)

class IntentDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            key: torch.tensor(value[idx])
            for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(
            self.labels[idx], dtype=torch.long
        )
        return item

train_dataset = IntentDataset(train_enc, train_label)
test_dataset = IntentDataset(test_enc, test_label)

# Memuat pretrained IndoBERT
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(encoder.classes_),
    id2label={
        i: label for i, label in enumerate(encoder.classes_)
    },
    label2id={
        label: i for i, label in enumerate(encoder.classes_)
    }
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions)
    }

training_args = TrainingArguments(
    output_dir="models/intent_training",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=10,
    weight_decay=0.01,
    logging_steps=1,
    report_to="none",
    load_best_model_at_end=True
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)

# Fine-tuning
trainer.train()

# Evaluasi
result = trainer.predict(test_dataset)
predictions = np.argmax(result.predictions, axis=-1)

print("\nHASIL EVALUASI")
print(classification_report(
    test_label,
    predictions,
    labels=list(range(len(encoder.classes_))),
    target_names=encoder.classes_,
    zero_division=0
))

# Menyimpan model
model.save_pretrained("models/intent_model")
tokenizer.save_pretrained("models/intent_model")

# Menyimpan label
import json

with open("models/intent_model/labels.json", "w") as f:
    json.dump(encoder.classes_.tolist(), f)

print("\nModel berhasil disimpan!")

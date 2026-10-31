
import streamlit as st
import torch
import json

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification
)

from src.knowledge_base import diagnose
from src.generative_response import generate_agri_response


# ==========================================
# KONFIGURASI
# ==========================================

INTENT_PATH = "models/intent_model"
NER_PATH = "models/ner_model"

st.set_page_config(
    page_title="AgriBot",
    page_icon="🌱",
    layout="centered"
)


# ==========================================
# LOAD MODEL INTENT
# ==========================================

@st.cache_resource
def load_intent_model():
    tokenizer = AutoTokenizer.from_pretrained(INTENT_PATH)

    model = AutoModelForSequenceClassification.from_pretrained(
        INTENT_PATH
    )

    with open(
        f"{INTENT_PATH}/labels.json",
        encoding="utf-8"
    ) as f:
        labels = json.load(f)

    model.eval()

    return tokenizer, model, labels


# ==========================================
# LOAD MODEL NER
# ==========================================

@st.cache_resource
def load_ner_model():
    tokenizer = AutoTokenizer.from_pretrained(
        NER_PATH,
        use_fast=True
    )

    model = AutoModelForTokenClassification.from_pretrained(
        NER_PATH
    )

    model.eval()

    return tokenizer, model


# ==========================================
# EKSTRAKSI ENTITAS NER
# ==========================================

def extract_entities(sentence, tokenizer, model):

    words = sentence.split()

    encoding = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**encoding)

    predictions = torch.argmax(
        outputs.logits,
        dim=-1
    )[0].tolist()

    word_ids = encoding.word_ids(batch_index=0)
    id2label = model.config.id2label

    token_results = []
    entities = []

    previous_word_id = None

    # Mengambil prediksi untuk setiap kata
    for token_index, word_id in enumerate(word_ids):

        if word_id is None:
            continue

        # Mengabaikan subword lanjutan
        if word_id == previous_word_id:
            continue

        predicted_id = predictions[token_index]

        label = id2label.get(
            predicted_id,
            id2label.get(str(predicted_id), "O")
        )

        token_results.append({
            "word": words[word_id],
            "label": label
        })

        previous_word_id = word_id

    # Menggabungkan BIO tags
    current_entity = None

    for item in token_results:

        word = item["word"]
        label = item["label"]

        if label == "O":

            if current_entity is not None:
                entities.append(current_entity)
                current_entity = None

            continue

        if label.startswith("B-"):

            if current_entity is not None:
                entities.append(current_entity)

            current_entity = {
                "type": label[2:],
                "text": word
            }

        elif label.startswith("I-"):

            entity_type = label[2:]

            if (
                current_entity is not None
                and current_entity["type"] == entity_type
            ):
                current_entity["text"] += " " + word

            else:
                current_entity = {
                    "type": entity_type,
                    "text": word
                }

    if current_entity is not None:
        entities.append(current_entity)

    return token_results, entities


# ==========================================
# KLASIFIKASI INTENT
# ==========================================

def predict_intent(prompt, tokenizer, model, labels):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=64
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )

    confidence, prediction = probabilities.max(dim=-1)

    intent = labels[prediction.item()]
    confidence_value = confidence.item()

    return intent, confidence_value


# ==========================================
# HEADER APLIKASI
# ==========================================

st.title("🌱 AgriBot")

st.subheader(
    "AI Assistant Analisis Gejala Tanaman"
)

st.write(
    "Ceritakan kondisi tanaman Anda untuk mendapatkan "
    "analisis awal dan rekomendasi nutrisi."
)

st.caption(
    "Didukung oleh IndoBERT dan Generative AI Gemini."
)


# ==========================================
# MEMUAT MODEL
# ==========================================

intent_ready = False
ner_ready = False

try:
    intent_tokenizer, intent_model, intent_labels = (
        load_intent_model()
    )
    intent_ready = True

except Exception as e:
    st.error(
        f"Model Intent Classification gagal dimuat: {e}"
    )


try:
    ner_tokenizer, ner_model = load_ner_model()
    ner_ready = True

except Exception as e:
    st.warning(
        f"Model NER belum tersedia: {e}"
    )


if intent_ready and ner_ready:
    st.success(
        "Model IndoBERT Intent Classification dan NER siap digunakan."
    )

elif intent_ready:
    st.warning(
        "Intent Classification siap, tetapi model NER belum tersedia."
    )


# ==========================================
# RIWAYAT DAN KONTEKS DIAGNOSIS
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "diagnosis_context" not in st.session_state:
    st.session_state.diagnosis_context = []


# ==========================================
# TOMBOL RESET PERCAKAPAN
# ==========================================

if st.session_state.messages:

    if st.button("🗑️ Mulai Percakapan Baru"):

        st.session_state.messages = []
        st.session_state.diagnosis_context = []

        st.rerun()


# ==========================================
# TAMPILKAN RIWAYAT CHAT
# ==========================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if (
            message["role"] == "assistant"
            and message.get("ner_details")
        ):

            with st.expander("Hasil ekstraksi entitas (NER)"):

                for item in message["ner_details"]:
                    st.write(
                        f"**{item['type']}**: {item['text']}"
                    )


# ==========================================
# INPUT PENGGUNA
# ==========================================

prompt = st.chat_input(
    "Ceritakan gejala tanaman..."
)


if prompt:

    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):

        answer_placeholder = st.empty()

        ner_details = []
        diagnosis_result = None

        intent = "tidak_diketahui"
        confidence_value = 0.0

        if not intent_ready:

            answer = (
                "Model Intent Classification belum siap digunakan."
            )

            answer_placeholder.error(answer)

        else:

            # ==================================
            # INTENT CLASSIFICATION INDO-BERT
            # ==================================

            intent, confidence_value = predict_intent(
                prompt,
                intent_tokenizer,
                intent_model,
                intent_labels
            )

            # ==================================
            # KELOLA KONTEKS PERCAKAPAN
            # ==================================

            if (
                intent == "diagnosa_gejala"
                and confidence_value >= 0.60
            ):

                # Simpan pesan diagnosis terbaru
                st.session_state.diagnosis_context.append(prompt)

                # Batasi konteks agar tidak terlalu panjang
                st.session_state.diagnosis_context = (
                    st.session_state.diagnosis_context[-6:]
                )

                # Gabungkan seluruh informasi diagnosis
                combined_context = " ".join(
                    st.session_state.diagnosis_context
                )

                # ==================================
                # NER PADA KONTEKS GABUNGAN
                # ==================================

                if ner_ready:

                    token_results, ner_details = extract_entities(
                        combined_context,
                        ner_tokenizer,
                        ner_model
                    )

                # ==================================
                # KNOWLEDGE BASE
                # ==================================

                diagnosis_result = diagnose(
                    combined_context,
                    ner_details
                )

                # Simpan konteks agar dapat diteruskan ke Gemini
                diagnosis_result["observed_context"] = (
                    combined_context
                )

            else:

                # Pertanyaan non-diagnosis memulai konteks baru
                st.session_state.diagnosis_context = []

            # ==================================
            # GENERATIVE AI GEMINI
            # ==================================

            with st.spinner(
                "AgriBot sedang menyusun jawaban..."
            ):

                answer = generate_agri_response(
                    user_message=prompt,
                    intent=intent,
                    confidence=confidence_value,
                    diagnosis=diagnosis_result,
                    entities=ner_details
                )

            # ==================================
            # TAMPILKAN JAWABAN
            # ==================================

            answer_placeholder.markdown(answer)

            st.caption(
                f"Intent: {intent} | "
                f"Confidence IndoBERT: {confidence_value:.2%}"
            )

            if ner_details:

                with st.expander(
                    "Hasil ekstraksi entitas (NER)"
                ):

                    st.write(
                        "Informasi yang dikenali dari konteks percakapan:"
                    )

                    for item in ner_details:
                        st.write(
                            f"**{item['type']}**: {item['text']}"
                        )

            elif (
                intent == "diagnosa_gejala"
                and not ner_ready
            ):

                st.warning(
                    "Model NER belum tersedia. "
                    "Ekstraksi entitas tidak dapat dilakukan."
                )

        # ==================================
        # SIMPAN RIWAYAT CHAT
        # ==================================

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "ner_details": ner_details
        })

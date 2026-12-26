
import hashlib

import chromadb

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.document_loader import process_agriculture_documents


# ==========================================
# KONFIGURASI DATABASE AGRIBOT
# ==========================================

VECTOR_DB_PATH = "./vector_db_pertanian"
COLLECTION_NAME = "agribot_knowledge"

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

BATCH_SIZE = 64


# ==========================================
# MODEL EMBEDDING
# ==========================================

def load_embedding_model():

    print("\nMemuat model embedding...")

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True
        }
    )


# ==========================================
# ID CHUNK
# ==========================================

def create_chunk_id(chunk):

    metadata = chunk.metadata

    unique_text = (
        str(metadata.get("source_hash", ""))
        + "|"
        + str(metadata.get("page", ""))
        + "|"
        + chunk.page_content
    )

    return hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()


# ==========================================
# MEMBANGUN DATABASE
# ==========================================

def build_vector_database():

    print("\n========== INGESTION AGRIBOT ==========")

    chunks = process_agriculture_documents()

    if not chunks:
        raise ValueError(
            "Tidak ada chunk pertanian yang dapat dimasukkan."
        )

    unique_items = {}

    for chunk in chunks:
        chunk_id = create_chunk_id(chunk)
        unique_items[chunk_id] = chunk

    ids = list(unique_items.keys())
    chunks = list(unique_items.values())

    print(f"\nChunk unik untuk database: {len(chunks)}")

    client = chromadb.PersistentClient(
        path=VECTOR_DB_PATH
    )

    existing_collections = [
        collection.name
        for collection in client.list_collections()
    ]

    if COLLECTION_NAME in existing_collections:
        print("\nMenghapus collection lama AgriBot...")
        client.delete_collection(COLLECTION_NAME)

    embeddings = load_embedding_model()

    vector_db = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )

    total = len(chunks)

    for start in range(0, total, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total)

        print(
            f"\nMemasukkan chunk {start + 1} sampai "
            f"{end} dari {total}"
        )

        vector_db.add_documents(
            documents=chunks[start:end],
            ids=ids[start:end]
        )

    total_data = vector_db._collection.count()

    print("\n========== INGESTION SELESAI ==========")
    print(f"Chunk diproses : {total}")
    print(f"Data database  : {total_data}")
    print(f"Lokasi         : {VECTOR_DB_PATH}")
    print(f"Collection     : {COLLECTION_NAME}")

    if total_data != total:
        raise RuntimeError(
            "Jumlah data database tidak sesuai."
        )

    return vector_db


if __name__ == "__main__":
    build_vector_database()

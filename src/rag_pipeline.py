import re
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ==========================================
# KONFIGURASI DATABASE
# ==========================================

VECTOR_DB_PATH = "./vector_db_pertanian"
COLLECTION_NAME = "agribot_knowledge"

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

CANDIDATE_K = 40
MAX_REFERENCES = 3


# ==========================================
# STOPWORDS
# ==========================================

STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "pada", "dengan",
    "untuk", "atau", "dalam", "adalah", "itu", "ini",
    "bagaimana", "apa", "apakah", "mengapa", "kenapa",
    "cara", "agar", "supaya", "bisa", "dapat", "akan",
    "sudah", "telah", "oleh", "sebagai", "secara",
    "suatu", "lebih", "sangat", "juga", "tidak", "belum",
    "tanaman", "tumbuhan"
}

NUTRIENT_SYMBOLS = {
    "n", "p", "k", "s", "b", "fe", "zn", "mg", "ca", "cu", "mo"
}


# ==========================================
# PERLUASAN ISTILAH PERTANIAN
# ==========================================

QUERY_SYNONYMS = {
    "menguning": {
        "kuning", "klorosis", "daun kuning",
        "perubahan warna daun"
    },
    "kuning": {
        "menguning", "klorosis", "daun kuning"
    },
    "klorosis": {
        "menguning", "daun kuning", "kekurangan unsur hara"
    },
    "layu": {
        "kelayuan", "tanaman layu", "wilting"
    },
    "kerdil": {
        "pertumbuhan terhambat", "stunting",
        "pertumbuhan tanaman terhambat"
    },
    "bercak": {
        "bercak daun", "lesi", "nekrosis", "spot"
    },
    "busuk": {
        "pembusukan", "busuk akar", "busuk batang"
    },
    "kekurangan": {
        "defisiensi", "kahat", "kekahatan"
    },
    "hara": {
        "nutrisi", "unsur hara", "mineral"
    },
    "pupuk": {
        "pemupukan", "pemberian pupuk", "fertilizer"
    },
    "tanah": {
        "media tanam", "kondisi tanah", "kesuburan tanah"
    },
    "hama": {
        "serangga pengganggu", "organisme pengganggu"
    },
    "penyakit": {
        "patogen", "infeksi", "gangguan tanaman"
    },
    "nitrogen": {
        "nitrogen", "urea", "unsur n", "N"
    },
    "fosfor": {
        "phosphorus", "fosfat", "unsur p", "P"
    },
    "kalium": {
        "potasium", "potassium", "unsur k", "K"
    },
    "magnesium": {
        "unsur mg", "Mg"
    },
    "besi": {
        "zat besi", "iron", "unsur fe", "Fe"
    },
    "seng": {
        "zinc", "unsur zn", "Zn"
    },
    "boron": {
        "unsur b", "B"
    },
    "kedelai": {
        "soybean", "tanaman kedelai"
    }
}


# ==========================================
# MEMUAT MODEL DAN DATABASE
# ==========================================

@lru_cache(maxsize=1)
def load_embedding_model():
    print("Memuat model embedding...")

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


@lru_cache(maxsize=1)
def load_vector_database():
    print("Memuat database pengetahuan pertanian...")

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=VECTOR_DB_PATH,
        embedding_function=load_embedding_model()
    )


# ==========================================
# EKSTRAKSI KATA KUNCI
# ==========================================

def extract_keywords(text):
    if not text:
        return set()

    words = re.findall(r"[a-zA-Z0-9]+", text.lower())

    return {
        word for word in words
        if word not in STOPWORDS
        and (len(word) > 2 or word in NUTRIENT_SYMBOLS)
    }


def expand_query_keywords(question):
    keywords = extract_keywords(question)
    expanded = set(keywords)

    for keyword in keywords:
        synonyms = QUERY_SYNONYMS.get(keyword, set())

        for synonym in synonyms:
            expanded.update(extract_keywords(synonym))

    return expanded


# ==========================================
# PENILAIAN KECOCOKAN KATA KUNCI
# ==========================================

def calculate_keyword_match(question, content):
    if not content:
        return 0, [], 0.0

    expanded_keywords = expand_query_keywords(question)
    content_keywords = extract_keywords(content)

    matched_terms = sorted(
        expanded_keywords.intersection(content_keywords)
    )

    keyword_score = float(len(matched_terms))

    return len(matched_terms), matched_terms, keyword_score


# ==========================================
# EKSTRAKSI BUKTI DARI DOKUMEN
# ==========================================

def extract_evidence(content, matched_terms):
    if not content:
        return ""

    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip()
    ]

    evidence_lines = []

    for line in lines:
        line_keywords = extract_keywords(line)

        if any(term in line_keywords for term in matched_terms):
            evidence_lines.append(line)

        if len(evidence_lines) >= 6:
            break

    if evidence_lines:
        return "\n".join(evidence_lines)[:1500]

    return content[:1200].strip()


# ==========================================
# PENGGABUNGAN REFERENSI
# ==========================================

def merge_retrieved_references(references):
    merged = []
    seen = set()

    for reference in references:
        key = (
            reference.get("source", ""),
            reference.get("page", "")
        )

        if key in seen:
            continue

        seen.add(key)
        merged.append(reference)

    return merged


# ==========================================
# RETRIEVAL HYBRID SEMANTIK + KATA KUNCI
# ==========================================

def retrieve_references(question, k=MAX_REFERENCES):
    if not question or not question.strip():
        return []

    db = load_vector_database()

    search_k = max(CANDIDATE_K, k * 5)

    results = db.similarity_search_with_score(
        question.strip(),
        k=search_k
    )

    candidates = []

    for document, distance in results:
        metadata = document.metadata or {}
        content = document.page_content or ""

        match_count, matched_terms, keyword_score = (
            calculate_keyword_match(question, content)
        )

        try:
            distance = float(distance)
        except (TypeError, ValueError):
            distance = 1.0

        # Jarak semantik lebih kecil berarti dokumen lebih relevan.
        semantic_score = 1.0 / (1.0 + max(distance, 0.0))

        # Kata kunci menjadi penguat, bukan satu-satunya penentu.
        combined_score = (
            semantic_score
            + min(keyword_score, 8.0) * 0.04
        )

        title = metadata.get("title") or metadata.get("source") or (
            "Judul tidak tersedia"
        )

        reference = {
            "title": title,
            "source": metadata.get("source", "Sumber tidak tersedia"),
            "page": metadata.get("page", "Tidak tersedia"),
            "printed_page": "Tidak tersedia",
            "page_label": metadata.get("page_label", ""),
            "category": metadata.get("category", "Pertanian Umum"),
            "document_type": metadata.get(
                "document_type", "Referensi Pertanian"
            ),
            "distance": distance,
            "semantic_score": semantic_score,
            "keyword_score": keyword_score,
            "matched_terms": matched_terms,
            "match_count": match_count,
            "combined_score": combined_score,
            "evidence": extract_evidence(content, matched_terms),
            "content": content
        }

        candidates.append(reference)

    candidates.sort(
        key=lambda item: item["combined_score"],
        reverse=True
    )

    candidates = merge_retrieved_references(candidates)

    return candidates[:k]


# ==========================================
# MEMBANGUN KONTEKS UNTUK GEMINI
# ==========================================

def build_context(references):
    if not references:
        return ""

    context_parts = []

    for index, reference in enumerate(references, 1):
        context_parts.append(
            f"""
[REFERENSI {index}]
Judul: {reference.get("title", "Tidak tersedia")}
Sumber: {reference.get("source", "Tidak tersedia")}
Kategori: {reference.get("category", "Tidak tersedia")}
Halaman PDF: {reference.get("page", "Tidak tersedia")}

Isi referensi:
{reference.get("evidence") or reference.get("content", "")}
"""
        )

    return "\n".join(context_parts)


# ==========================================
# KOMPATIBILITAS FUNGSI LAMA
# ==========================================

def has_topic_match(question, title, content):
    _, _, score = calculate_keyword_match(
        question,
        f"{title or ''} {content or ''}"
    )
    return score > 0


if __name__ == "__main__":
    test_questions = [
        "Mengapa daun tanaman kedelai menguning?",
        "Apa gejala tanaman yang kekurangan nitrogen?",
        "Bagaimana cara mengetahui kebutuhan pupuk berdasarkan analisis tanah?"
    ]

    for question in test_questions:
        print("\n" + "=" * 70)
        print("PERTANYAAN:", question)

        references = retrieve_references(question, k=3)

        for index, reference in enumerate(references, 1):
            print(f"\nREFERENSI {index}")
            print("Judul:", reference["title"])
            print("Sumber:", reference["source"])
            print("Halaman:", reference["page"])
            print("Kategori:", reference["category"])
            print("Jarak semantik:", round(reference["distance"], 4))
            print("Kata kunci:", reference["matched_terms"])
            print("Bukti:", reference["evidence"][:400])

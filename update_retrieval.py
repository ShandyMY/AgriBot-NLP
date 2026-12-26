
from pathlib import Path

path = Path("src/rag_pipeline.py")
code = path.read_text(encoding="utf-8")

start_marker = "def retrieve_references("
end_marker = "# ==========================================\n# 7. MEMBANGUN KONTEKS GEMINI"

start = code.find(start_marker)
end = code.find(end_marker, start)

if start == -1 or end == -1:
    raise RuntimeError(
        "Batas fungsi retrieve_references tidak ditemukan. "
        "File tidak diubah."
    )

new_function = '''def retrieve_references(
    question,
    k=MAX_REFERENCES,
    candidate_k=CANDIDATE_K
):
    """
    Mengambil referensi fikih menggunakan pencarian semantik
    yang didukung pencocokan kata kunci dan skor otoritas.
    """

    if not question or not question.strip():
        return []

    vector_db = load_vector_database()

    # 1. Pencarian semantik ke seluruh database.
    results = vector_db.similarity_search_with_score(
        question.strip(),
        k=candidate_k
    )

    if not results:
        return []

    candidates = []

    # 2. Evaluasi setiap hasil pencarian.
    for document, distance in results:
        metadata = document.metadata or {}
        content = document.page_content or ""

        if not content.strip():
            continue

        title = metadata.get(
            "title",
            "Dokumen Fatwa MUI"
        )

        if not has_topic_match(question, title, content):
            continue

        match_count, matched_terms, keyword_score = (
            calculate_keyword_match(question, content)
        )

        evidence = extract_evidence(content, matched_terms)

        if not evidence:
            evidence = content[:4000]

        candidates.append({
            "title": title,
            "source": metadata.get("source", "Tidak diketahui"),
            "page": metadata.get("page"),
            "printed_page": metadata.get("printed_page"),
            "content": content,
            "evidence": evidence,
            "distance": float(distance),
            "matched_terms": matched_terms,
            "match_count": match_count,
            "keyword_score": keyword_score,
            "authority_score": calculate_authority_score(content)
        })

    if not candidates:
        return []

    # 3. Prioritaskan kemiripan semantik.
    candidates.sort(
        key=lambda item: (
            item["distance"],
            -item["keyword_score"],
            -item["authority_score"]
        )
    )

    # 4. Batasi kandidat sebelum penggabungan.
    candidates = candidates[:candidate_k]

    # 5. Gabungkan chunk dari halaman berdekatan.
    merged_candidates = merge_retrieved_references(candidates)

    merged_candidates.sort(
        key=lambda item: (
            item["distance"],
            -item["keyword_score"],
            -item["authority_score"]
        )
    )

    return merged_candidates[:k]


'''

updated_code = code[:start] + new_function + code[end:]

path.write_text(updated_code, encoding="utf-8")

print("Fungsi retrieve_references berhasil diperbarui.")

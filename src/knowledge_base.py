
KB = [
    {
        "nutrient": "Magnesium (Mg)",
        "recommendation": (
            "Gejala daun tua menguning sementara tulang daun tetap hijau "
            "dapat mengarah pada kemungkinan kekurangan Magnesium. "
            "Kieserit merupakan salah satu sumber Magnesium. "
            "Periksa kondisi tanah dan kebutuhan tanaman sebelum "
            "menentukan tindakan pemupukan."
        ),
        "condition": "magnesium"
    },
    {
        "nutrient": "Nitrogen (N)",
        "recommendation": (
            "Gejala daun menguning secara merata dapat mengarah pada "
            "kemungkinan kekurangan Nitrogen. Urea atau ZA dapat menjadi "
            "sumber Nitrogen. Periksa kondisi tanaman dan tanah terlebih dahulu."
        ),
        "condition": "nitrogen"
    },
    {
        "nutrient": "Kalium (K)",
        "recommendation": (
            "Gejala tepi daun mengering atau berwarna cokelat dapat "
            "mengarah pada kemungkinan kekurangan Kalium. KCl atau ZK "
            "dapat menjadi sumber Kalium. Pastikan penyebab gejala "
            "sebelum menentukan pemupukan."
        ),
        "condition": "kalium"
    },
    {
        "nutrient": "Fosfor (P)",
        "recommendation": (
            "Perubahan warna daun menjadi ungu dapat mengarah pada "
            "kemungkinan kekurangan Fosfor. SP-36 merupakan salah satu "
            "sumber Fosfor. Periksa kondisi tanaman dan tanah terlebih dahulu."
        ),
        "condition": "fosfor"
    }
]


def diagnose(text, entities=None):

    text = text.lower()

    # ======================================
    # EKSTRAKSI ENTITAS NER
    # ======================================

    extracted = {}

    if entities:

        for entity in entities:

            entity_type = entity["type"]
            entity_text = entity["text"]

            if entity_type not in extracted:
                extracted[entity_type] = []

            extracted[entity_type].append(
                entity_text.lower()
            )

    plants = extracted.get("TANAMAN", [])
    parts = extracted.get("BAGIAN", [])
    symptoms = extracted.get("GEJALA", [])
    colors = extracted.get("WARNA", [])

    plant = ", ".join(dict.fromkeys(plants)) if plants else "Belum dikenali"
    part = ", ".join(dict.fromkeys(parts)) if parts else "Belum dikenali"
    symptom = ", ".join(dict.fromkeys(symptoms))
    color = ", ".join(dict.fromkeys(colors))

    # ======================================
    # KATA KUNCI GEJALA
    # ======================================

    yellow = any(
        word in text
        for word in [
            "kuning",
            "menguning",
            "kekuningan"
        ]
    )

    purple = any(
        word in text
        for word in [
            "ungu",
            "keunguan"
        ]
    )

    brown_or_dry = any(
        word in text
        for word in [
            "cokelat",
            "coklat",
            "kering",
            "mengering"
        ]
    )

    black = any(
        word in text
        for word in [
            "hitam",
            "menghitam"
        ]
    )

    wilt = any(
        word in text
        for word in [
            "layu",
            "terkulai",
            "kelayuan"
        ]
    )

    # ======================================
    # KEMUNGKINAN KEKURANGAN MAGNESIUM
    # ======================================

    old_leaf = any(
        word in text
        for word in [
            "daun tua",
            "daun bagian bawah",
            "dari bawah"
        ]
    )

    green_veins = (
        "tulang daun" in text
        and (
            "hijau" in text
            or "tetap hijau" in text
        )
    )

    if yellow and old_leaf and green_veins:

        return {
            "nutrient": KB[0]["nutrient"],
            "recommendation": KB[0]["recommendation"],
            "plant": plant,
            "part": part,
            "symptom": symptom,
            "color": color,
            "observed_context": text
        }

    # ======================================
    # KEMUNGKINAN KEKURANGAN NITROGEN
    # ======================================

    if yellow:

        if (
            "merata" in text
            or "seluruh daun" in text
        ):

            return {
                "nutrient": KB[1]["nutrient"],
                "recommendation": KB[1]["recommendation"],
                "plant": plant,
                "part": part,
                "symptom": symptom,
                "color": color,
                "observed_context": text
            }

        return {
            "nutrient": "Belum dapat ditentukan",
            "recommendation": (
                "Daun yang menguning dapat disebabkan oleh beberapa faktor. "
                "Saya memerlukan informasi tambahan:\n\n"
                "1. Apakah daun yang menguning merupakan daun tua atau muda?\n"
                "2. Apakah tulang daun masih berwarna hijau?\n"
                "3. Apakah daun menguning secara merata atau hanya sebagian?\n"
                "4. Bagaimana kondisi penyiraman dan pemupukannya?"
            ),
            "plant": plant,
            "part": part,
            "symptom": symptom,
            "color": color,
            "observed_context": text
        }

    # ======================================
    # KEMUNGKINAN KEKURANGAN FOSFOR
    # ======================================

    if purple:

        return {
            "nutrient": KB[3]["nutrient"],
            "recommendation": KB[3]["recommendation"],
            "plant": plant,
            "part": part,
            "symptom": symptom,
            "color": color,
            "observed_context": text
        }

    # ======================================
    # KEMUNGKINAN KEKURANGAN KALIUM
    # ======================================

    if (
        "tepi" in text
        and brown_or_dry
    ):

        return {
            "nutrient": KB[2]["nutrient"],
            "recommendation": KB[2]["recommendation"],
            "plant": plant,
            "part": part,
            "symptom": symptom,
            "color": color,
            "observed_context": text
        }

    # ======================================
    # GEJALA LAIN
    # ======================================

    if black or wilt or brown_or_dry:

        return {
            "nutrient": "Belum dapat ditentukan",
            "recommendation": (
                "Gejala tersebut belum cukup spesifik untuk menentukan "
                "kemungkinan kekurangan unsur hara. Penyebabnya dapat "
                "berasal dari faktor lingkungan, penyiraman, penyakit, "
                "atau kondisi tanah.\n\n"
                "Mohon jelaskan sejak kapan gejala muncul, apakah "
                "menyebar ke bagian lain, dan bagaimana kondisi "
                "penyiraman serta pemupukannya."
            ),
            "plant": plant,
            "part": part,
            "symptom": symptom,
            "color": color,
            "observed_context": text
        }

    # ======================================
    # INFORMASI BELUM CUKUP
    # ======================================

    return {
        "nutrient": "Belum dapat ditentukan",
        "recommendation": (
            "Informasi gejala belum cukup untuk menentukan kemungkinan "
            "penyebabnya. Mohon jelaskan perubahan warna, bentuk gejala, "
            "bagian tanaman yang terkena, dan pola penyebarannya."
        ),
        "plant": plant,
        "part": part,
        "symptom": symptom,
        "color": color,
        "observed_context": text
    }

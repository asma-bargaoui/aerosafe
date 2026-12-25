"""Ajoute les sigles d'aviation aux questions (expression longue -> sigle)."""

import re

# Motifs appliques a la question en minuscules, sans tirets ni espaces multiples.
# Sens unique : un sigle n'est jamais developpe (RA = aussi radio altimeter).
ABBREVIATIONS = {
    "RA": r"resolution advisor(y|ies)",
    "TA": r"traffic advisor(y|ies)",
    "NMAC": r"near (mid air|midair) collision",
    "GPWS": r"ground proximity warning",
    "ATC": r"air traffic control",
    "TCAS": r"traffic collision avoidance system",
    "APU": r"auxiliary power unit",
    "ILS": r"instrument landing system",
    "FMS": r"flight management system",
    "MEL": r"minimum equipment list",
}


def expand_query(query: str) -> str:
    """Retourne la question, suivie des sigles des expressions trouvees."""
    # Tirets (y compris les tirets longs) et espaces multiples -> un espace
    text = re.sub(r"[\s\-\u2010-\u2015]+", " ", query.lower())
    added = [
        acronym
        for acronym, pattern in ABBREVIATIONS.items()
        if re.search(rf"\b{pattern}", text)
        and not re.search(rf"\b{acronym.lower()}s?\b", text)
    ]
    return " ".join([query, *added])

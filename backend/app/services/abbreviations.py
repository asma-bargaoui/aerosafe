"""Sigles d'aviation dans les questions (expression longue -> sigle)."""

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


SEPARATOR = r"[\s\-\u2010-\u2015]+"  # espaces et tirets, y compris les tirets longs


def _whole_words(pattern: str) -> str:
    """Motif limite a des mots entiers, pluriel accepte."""
    plural = "" if pattern.endswith("(y|ies)") else "s?"  # deja prevu pour advisor(y|ies)
    return rf"\b{pattern}{plural}\b"


def replace_with_acronyms(query: str) -> str:
    """Remplace chaque expression longue par son sigle, sans toucher au reste.

    Quand le sigle accompagne deja l'expression entre parentheses, il n'est
    garde qu'une fois : "resolution advisory (RA)" -> "RA".
    """
    for acronym, pattern in ABBREVIATIONS.items():
        long_form = _whole_words(pattern.replace(" ", SEPARATOR))
        short_form = rf"\b{acronym}s?\b"
        for found in (
            rf"{long_form}\s*\(\s*{short_form}\s*\)",
            rf"{short_form}\s*\(\s*{long_form}\s*\)",
            long_form,
        ):
            query = re.sub(found, acronym, query, flags=re.IGNORECASE)
    return query


def expand_query(query: str) -> str:
    """Retourne la question, suivie des sigles des expressions trouvees."""
    # Tirets et espaces multiples -> un espace
    text = re.sub(SEPARATOR, " ", query.lower())
    added = [
        acronym
        for acronym, pattern in ABBREVIATIONS.items()
        if re.search(_whole_words(pattern), text)
        and not re.search(rf"\b{acronym.lower()}s?\b", text)
    ]
    return " ".join([query, *added])

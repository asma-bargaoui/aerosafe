"""Lecture du CSV ASRS et correspondance entre ses colonnes et nos champs.

L'export ASRS a deux lignes d'en-tete (groupe + sous-champ), par exemple
("Report 1", "Narrative"). On les aplatit en "Report 1 | Narrative".

Les noms ci-dessous sont des hypotheses (chapitre 5.2 du cahier des charges) :
lancer `python -m ingestion.inspect_csv` sur le vrai export, puis corriger
COLUMN_CANDIDATES si besoin.
"""

from __future__ import annotations

import pandas as pd

# champ AeroSafe -> noms possibles dans l'export ASRS (apres aplatissement)
COLUMN_CANDIDATES: dict[str, list[str]] = {
    "acn": ["ACN"],
    "date": ["Time | Date"],
    "aircraft": ["Aircraft 1 | Make Model Name"],
    "flight_phase": ["Aircraft 1 | Flight Phase"],
    "anomaly": ["Events | Anomaly"],
    "factors": ["Assessments | Contributing Factors / Situations"],
    "detector": ["Events | Detector"],  # ex. "Automation Aircraft RA" (TCAS RA), pour F21
    "conditions": ["Environment | Flight Conditions"],
    "narrative": ["Report 1 | Narrative"],
    "synopsis": ["Report 1 | Synopsis"],
}

REQUIRED_FIELDS = ("acn", "narrative")

# champs qui contiennent plusieurs valeurs separees par ";"
MULTI_VALUE_FIELDS = ("anomaly", "factors", "detector", "conditions")


def flatten(col: tuple | str) -> str:
    """('Report 1', 'Narrative') -> 'Report 1 | Narrative'."""
    if isinstance(col, str):
        col = (col,)
    parts = [str(c).strip() for c in col]
    return " | ".join(p for p in parts if p and not p.startswith("Unnamed") and p != "nan")


def load_asrs(path: str) -> pd.DataFrame:
    """Lit un export ASRS (2 lignes d'en-tete), toutes les valeurs en texte."""
    df = pd.read_csv(path, header=[0, 1], dtype=str, keep_default_na=False, na_values=[""])
    df.columns = [flatten(c) for c in df.columns]
    return df


def resolve_columns(columns: list[str]) -> tuple[dict[str, str], list[str]]:
    """Trouve la colonne du CSV pour chaque champ.

    Ordre : nom exact, puis meme nom sans tenir compte de la casse, puis une
    seule colonne qui finit par le sous-champ (ex. "| Narrative").
    Retourne (correspondance, champs introuvables).
    """
    mapping: dict[str, str] = {}
    missing: list[str] = []
    lowered = {c.lower(): c for c in columns}
    for field, candidates in COLUMN_CANDIDATES.items():
        found = None
        for cand in candidates:
            if cand in columns:
                found = cand
            elif cand.lower() in lowered:
                found = lowered[cand.lower()]
            else:
                last = cand.split("|")[-1].strip().lower()
                hits = [c for c in columns
                        if c.lower() == last or c.lower().endswith("| " + last)]
                if len(hits) == 1:
                    found = hits[0]
            if found:
                break
        if found:
            mapping[field] = found
        else:
            missing.append(field)
    return mapping, missing

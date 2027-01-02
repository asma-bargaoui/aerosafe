"""Filtres sur les metadonnees : phase de vol, avion et annees (F15).

`allowed` associe un champ des metadonnees aux valeurs brutes, presentes dans
les donnees, qui respectent le filtre. BM25 et Qdrant comparent ces memes
valeurs a l'identique : ils acceptent donc les memes extraits.
"""

from collections.abc import Iterable

FILTER_KEYS = ("flight_phase", "aircraft", "year_min", "year_max")


def _values(value) -> list:
    """Une metadonnee peut etre absente, un texte ou une liste."""
    if value is None:
        return []
    return list(value) if isinstance(value, list) else [value]


def _year(date: str) -> int | None:
    """'2021-01' -> 2021 ; None si la date ne commence pas par une annee."""
    year = str(date)[:4]
    return int(year) if len(year) == 4 and year.isdecimal() else None


def _is_blank(value) -> bool:
    """Vrai pour None et pour un texte vide ou fait d'espaces."""
    return value is None or (isinstance(value, str) and not value.strip())


def _check_types(wanted: dict) -> None:
    for key, value in wanted.items():
        if key in ("flight_phase", "aircraft"):
            if not isinstance(value, str):
                raise ValueError(f"{key} doit etre un texte, pas {type(value).__name__}.")
        # bool est une sous-classe de int : True serait lu comme l'annee 1
        elif not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{key} doit etre un entier, pas {type(value).__name__}.")


def resolve_filters(filters: dict, metadatas: Iterable[dict]) -> dict[str, set[str]]:
    """Traduit les filtres demandes en valeurs autorisees, champ par champ.

    Un champ filtre sans aucune valeur correspondante garde un ensemble vide.
    Les annees (year_min, year_max) deviennent des valeurs du champ 'date'.
    """
    unknown = sorted(set(filters) - set(FILTER_KEYS))
    if unknown:
        raise ValueError(
            f"Filtre inconnu : {', '.join(unknown)}. Filtres possibles : {', '.join(FILTER_KEYS)}."
        )
    wanted = {key: value for key, value in filters.items() if not _is_blank(value)}
    _check_types(wanted)
    year_min, year_max = wanted.get("year_min"), wanted.get("year_max")
    if year_min is not None and year_max is not None and year_min > year_max:
        raise ValueError(f"year_min ({year_min}) est apres year_max ({year_max}).")

    tests = {}
    if "flight_phase" in wanted:
        phase = wanted["flight_phase"].strip().casefold()
        tests["flight_phase"] = lambda value: (
            phase in (part.strip().casefold() for part in value.split(";"))
        )
    if "aircraft" in wanted:
        aircraft = wanted["aircraft"].strip().casefold()
        # Pas de decoupage : "Light Transport; Low Wing" est un seul avion
        tests["aircraft"] = lambda value: aircraft in value.casefold()
    if year_min is not None or year_max is not None:

        def in_period(value):
            year = _year(value)
            return (
                year is not None
                and (year_min is None or year >= year_min)
                and (year_max is None or year <= year_max)
            )

        tests["date"] = in_period

    allowed: dict[str, set[str]] = {field: set() for field in tests}
    for metadata in metadatas:
        for field, test in tests.items():
            allowed[field].update(v for v in _values(metadata.get(field)) if test(v))
    return allowed


def matches(metadata: dict, allowed: dict[str, set[str]]) -> bool:
    """Vrai si chaque champ filtre a au moins une valeur autorisee."""
    return all(
        any(value in values for value in _values(metadata.get(field)))
        for field, values in allowed.items()
    )

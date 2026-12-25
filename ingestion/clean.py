"""S2 : nettoyage des exports ASRS (F1).

    python -m ingestion.clean data/raw/asrs_2020.csv data/raw/asrs_2021.csv

Sorties dans data/processed/ :
  - incidents_clean.jsonl : un rapport propre par ligne (base du chunking et de
    la table PostgreSQL `incidents`)
  - clean_stats.json : combien de rapports sont entres, retires, et pourquoi
    (le prof pose des questions sur la volumetrie)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from ingestion.columns import MULTI_VALUE_FIELDS, REQUIRED_FIELDS, load_asrs, resolve_columns

MIN_NARRATIVE_CHARS = 200


def normalize_date(value: str | None) -> str | None:
    """ASRS donne l'annee et le mois : '202106' ou '2021-06' -> '2021-06'."""
    if not value:
        return None
    digits = re.sub(r"\D", "", str(value))
    if len(digits) >= 6:
        year, month = digits[:4], digits[4:6]
        if 1 <= int(month) <= 12:
            return f"{year}-{month}"
    if len(digits) == 4:
        return digits
    return None


def split_multi(value: str | None) -> list[str]:
    """'Conflict NMAC; Deviation - Altitude' -> ['Conflict NMAC', 'Deviation - Altitude']."""
    if not value:
        return []
    return [v.strip() for v in str(value).split(";") if v.strip()]


def squash_spaces(value: str | None) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text or None


def clean_reports(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    """Applique le nettoyage et retourne (rapports propres, statistiques)."""
    renamed = []
    for df in frames:
        mapping, missing = resolve_columns(list(df.columns))
        lacking = [f for f in REQUIRED_FIELDS if f in missing]
        if lacking:
            raise ValueError(f"Colonnes obligatoires introuvables : {lacking}. "
                             "Lancer ingestion.inspect_csv et corriger ingestion/columns.py")
        out = df[list(mapping.values())].rename(columns={v: k for k, v in mapping.items()})
        for field in missing:
            out[field] = None
        renamed.append(out)

    df = pd.concat(renamed, ignore_index=True)
    stats: dict = {"rows_in": len(df)}

    df["acn"] = df["acn"].map(squash_spaces)
    df["narrative"] = df["narrative"].map(squash_spaces)
    before = len(df)
    df = df.dropna(subset=["acn", "narrative"])
    stats["dropped_missing_acn_or_narrative"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates(subset=["acn"], keep="first")
    stats["dropped_duplicate_acn"] = before - len(df)

    before = len(df)
    df = df[df["narrative"].str.len() >= MIN_NARRATIVE_CHARS]
    stats[f"dropped_narrative_under_{MIN_NARRATIVE_CHARS}_chars"] = before - len(df)

    df = df.copy()
    df["date"] = df["date"].map(normalize_date)
    for field in ("aircraft", "flight_phase", "synopsis"):
        df[field] = df[field].map(squash_spaces)
    for field in MULTI_VALUE_FIELDS:
        df[field] = df[field].map(split_multi)

    stats["rows_out"] = len(df)
    dated = df["date"].dropna()
    stats["period"] = [dated.min(), dated.max()] if len(dated) else None
    stats["missing_date"] = int(df["date"].isna().sum())
    return df.reset_index(drop=True), stats


def write_jsonl(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in df.to_dict(orient="records"):
            rec = {k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in rec.items()}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Nettoyage des exports ASRS")
    ap.add_argument("inputs", nargs="+", help="un ou plusieurs exports CSV ASRS")
    ap.add_argument("--out-dir", default="data/processed")
    args = ap.parse_args()

    df, stats = clean_reports([load_asrs(p) for p in args.inputs])
    stats["inputs"] = args.inputs
    out = Path(args.out_dir)
    write_jsonl(df, out / "incidents_clean.jsonl")
    (out / "clean_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\n-> {out / 'incidents_clean.jsonl'}")


if __name__ == "__main__":
    main()

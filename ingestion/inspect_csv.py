"""S1 : inspecter un export ASRS et creer l'echantillon pour GitHub.

    python -m ingestion.inspect_csv data/raw/asrs_2020_2022.csv
    python -m ingestion.inspect_csv data/raw/asrs_2020_2022.csv --sample 100

Affiche les colonnes, la correspondance avec nos champs, le taux de valeurs
vides et quelques valeurs, pour remplir docs/donnees.md.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ingestion.columns import load_asrs, resolve_columns


def write_sample(src: str, dst: str, n: int) -> int:
    """Copie les 2 lignes d'en-tete + les n premiers rapports.

    On passe par le module csv (et pas par les lignes du fichier) parce que les
    recits contiennent des retours a la ligne entre guillemets.
    """
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with open(src, newline="", encoding="utf-8", errors="replace") as fin, \
            open(dst, "w", newline="", encoding="utf-8") as fout:
        reader, writer = csv.reader(fin), csv.writer(fout)
        written = 0
        for i, row in enumerate(reader):
            if i >= 2 and written >= n:
                break
            writer.writerow(row)
            if i >= 2:
                written += 1
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv_path")
    ap.add_argument("--sample", type=int, default=0,
                    help="ecrire N rapports dans data/raw/sample_asrs.csv")
    args = ap.parse_args()

    df = load_asrs(args.csv_path)
    print(f"Fichier : {args.csv_path}")
    print(f"Lignes  : {len(df)}   Colonnes : {len(df.columns)}\n")
    print("Colonnes du CSV (apres aplatissement) :")
    for c in df.columns:
        print(f"  - {c}")

    mapping, missing = resolve_columns(list(df.columns))
    print("\nCorrespondance avec nos champs :")
    for field, col in mapping.items():
        empty = df[col].isna().mean() * 100
        print(f"  {field:<13} <- {col:<50} vides : {empty:5.1f} %")
    if missing:
        print(f"\n!! Champs introuvables : {', '.join(missing)}"
              " -> corriger COLUMN_CANDIDATES dans ingestion/columns.py")

    for field in ("flight_phase", "aircraft", "anomaly"):
        if field in mapping:
            top = df[mapping[field]].dropna().str.split(";").explode().str.strip()
            print(f"\nTop 8 '{field}' :")
            print(top.value_counts().head(8).to_string())
    if "date" in mapping:
        dates = df[mapping["date"]].dropna()
        if len(dates):
            print(f"\nPeriode : {dates.min()} -> {dates.max()}")

    if args.sample:
        dst = "data/raw/sample_asrs.csv"
        n = write_sample(args.csv_path, dst, args.sample)
        print(f"\nEchantillon : {n} rapports ecrits dans {dst}")


if __name__ == "__main__":
    main()

# AeroSafe AI — partie M1 : Data & Ingestion

Ce dossier contient la partie M1 du projet : faire entrer des données propres et
vérifiées dans Qdrant. Il suit la structure du dépôt (chapitre 8 du cahier des
charges) : à fusionner dans le dépôt de l'équipe quand M4 l'a créé.

```
ingestion/
  columns.py        lecture du CSV ASRS (2 lignes d'en-tête) + correspondance des colonnes
  inspect_csv.py    S1 : inspecter un export, créer l'échantillon pour GitHub
  clean.py          S2 : nettoyage (F1) + statistiques de volumétrie
  chunk.py          S2 : chunking (F2), format du contrat A
  index_qdrant.py   S2 : indexation Qdrant (F2), sans doublon
tests/              tests pytest (faux données, sans réseau)
docs/donnees.md     documentation des données (à remplir avec les vrais chiffres)
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac : source .venv/bin/activate
pip install -r requirements-ingestion.txt
pytest -v                         # doit être vert
```

## S1 : export et échantillon

1. Sur https://asrs.arc.nasa.gov/search/database.html, filtrer sur des **années complètes**
   (par exemple 2021 à 2022) et exporter en CSV. Limite réelle : **5 000 rapports par export** ; découper par année ou par semestre (2021, 2022 S1, 2022 S2).
2. Mettre le fichier dans `data/raw/` (il reste en local, il est dans `.gitignore`).
3. Inspecter les colonnes et créer l'échantillon de 100 rapports :
   ```bash
   python -m ingestion.inspect_csv data/raw/asrs_2020_2022.csv --sample 100
   ```
   Si des champs sont « introuvables », corriger `COLUMN_CANDIDATES` dans `ingestion/columns.py`.
4. Remplir `docs/donnees.md` (lien, filtres, date, nombre de lignes, colonnes, valeurs vides).
5. Vérifier si « TCAS RA » est une valeur codée ou seulement dans le récit (noter le résultat).
6. Pousser sur une branche : `data/raw/sample_asrs.csv` et `docs/donnees.md` seulement.

## S2 : nettoyage, chunking, indexation

```bash
python -m ingestion.clean data/raw/asrs_2020_2022.csv      # -> data/processed/incidents_clean.jsonl + clean_stats.json
python -m ingestion.chunk                                   # -> data/processed/chunks.jsonl (350 tokens, overlap 50)
docker compose up -d qdrant                                 # compose de M4 (ou : docker run -p 6333:6333 qdrant/qdrant:v1.9.0)
python -m ingestion.index_qdrant --test-query "traffic alert during approach"
```

Relancer `index_qdrant` deux fois : le nombre de points ne doit pas changer.
Comparer 250 / 350 / 450 tokens avec M3 (`--size`) et noter le Recall@5 dans `docs/donnees.md`.

## Ce qui reste pour M1 (plus tard)

- Remplir la table PostgreSQL `incidents` depuis `incidents_clean.jsonl` (quand M4 a fixé les modèles SQLAlchemy).
- S3 : 5 000 rapports, données BM25 avec M2. S4 : endpoint `/api/v1/incidents/{acn}`, noms d'avions normalisés pour la BI.
- S5 : données du Source Drawer, contrôle de 20 fiches. S6 : 20 000 rapports.

Source des données : NASA ASRS. Rapports volontaires non vérifiés : ne remplace pas une analyse de sécurité officielle.

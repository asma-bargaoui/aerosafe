# Données — AeroSafe AI

> Responsable : M1 (Data & Ingestion). À tenir à jour à chaque nouvel export.
> Les cases `....` sont à remplir avec les vrais chiffres (sortie de `ingestion.inspect_csv` et `data/processed/clean_stats.json`).

## 1. Source

| | |
|---|---|
| Base | NASA ASRS (Aviation Safety Reporting System) |
| Lien | https://asrs.arc.nasa.gov/search/database.html |
| Type | Rapports d'incidents **volontaires**, anonymisés, non vérifiés |
| Format | Export CSV, **5 000 rapports maximum par export** (le cahier des charges disait 10 000 : corrigé), 2 lignes d'en-tête |
| Langue | Anglais |

## 2. Exports réalisés

| Fichier (local, pas dans Git) | Filtres utilisés | Date de téléchargement | Lignes |
|---|---|---|---|
| `data/raw/asrs_2021.csv` | Date of Incident : 01/2021 à 12/2021 | 24/12/2026 | 4 563 |
| `data/raw/asrs_2022_h1.csv` | Date of Incident : 01/2022 à 06/2022 | 24/12/2026 | 2 928 |
| `data/raw/asrs_2022_h2.csv` | Date of Incident : 07/2022 à 12/2022 | 24/12/2026 | 2 524 |
| **Total** | | | **10 015** (ACN tous uniques) |

Échantillon dans Git : `data/raw/sample_asrs.csv` (100 premiers rapports de 2021).

Remarque : 3 rapports ont une date hors de la période demandée (2002-06, 2012-07, 2020-12), probablement des incidents anciens signalés tard. On les garde pour le RAG ; on les exclut des graphiques par année.

Règle : exporter des **années complètes**, sinon les tendances par année sont fausses.

**Années complètes : 2021, 2022** → dans `.env` : `COMPLETE_YEARS=2021,2022`.

Limite réelle de l'export : **5 000 rapports par téléchargement** (le cahier des charges v1.1 dit encore 10 000, ch. 5.1 et fiche M1 : à corriger).

## 3. Colonnes utilisées

| Notre champ | Colonne ASRS (vérifiée sur le vrai CSV) | Valeurs vides | Usage |
|---|---|---|---|
| acn | `ACN` | 0 % | Identifiant, citation |
| date | `Time \| Date` | 0 % | Filtre, graphique par année |
| aircraft | `Aircraft 1 \| Make Model Name` | 0 % | Filtre, graphique (souvent une catégorie générique, ex. « Commercial Fixed Wing », « Small Aircraft » : à normaliser en S4 pour la BI) |
| flight_phase | `Aircraft 1 \| Flight Phase` | 4,0 % | Filtre, graphique |
| anomaly | `Events \| Anomaly` | 0 % | Graphique (plusieurs valeurs, séparées par `;`) |
| factors | `Assessments \| Contributing Factors / Situations` | 0,3 % | Facteurs **rapportés** |
| detector | `Events \| Detector` | 4,2 % | F21 : `Automation Aircraft RA` = TCAS RA (plusieurs valeurs, séparées par `;`) |
| conditions | `Environment \| Flight Conditions` | 42,7 % | Filtre (VMC, IMC) |
| narrative | `Report 1 \| Narrative` | 0 % | Texte principal du RAG |
| synopsis | `Report 1 \| Synopsis` | 0 % | Résumé en tête de chaque chunk |

À vérifier : est-ce que « TCAS RA » apparaît comme valeur codée (dans `anomaly` ou un autre champ) ou seulement dans le récit ? **Résultat : oui, le TCAS RA est codé**, dans `Events | Detector` (4,2 % de valeurs vides) : `Automation Aircraft RA` dans **157 rapports** (et `Automation Aircraft TA`, alerte de trafic, dans 136). Le mot « TCAS » n'apparaît pas dans la valeur codée, seulement dans les récits (254 rapports mentionnent « TCAS », dont 81 « TCAS RA » ou « resolution advisory »). Conséquences : l'exemple TCAS RA marche pour le **RAG** (texte, BM25 utile pour le sigle) **et** pour les **questions chiffrées** F21 (filtre `detector = Automation Aircraft RA`). Autres valeurs codées utiles : `Conflict NMAC` (1 030 rapports), `Conflict Airborne Conflict` (328), `Conflict Ground Conflict` (682) dans `Events | Anomaly`.

## 4. Nettoyage (`python -m ingestion.clean`)

| Étape | Rapports |
|---|---|
| Rapports en entrée | 10 015 |
| Retirés : ACN ou récit manquant | 0 |
| Retirés : ACN en double | 0 |
| Retirés : récit de moins de 200 caractères | 361 |
| **Rapports propres** | **9 654** |
| Période couverte | 2021-01 → 2022-12 (+ 3 dates isolées, voir § 2) |

Autres traitements : espaces multiples supprimés, date normalisée en `AAAA-MM`, champs à valeurs multiples découpés en listes.

## 5. Chunking (`python -m ingestion.chunk`)

- Taille cible 350 tokens, overlap 50, maximum 512 (tokenizer de `BAAI/bge-small-en-v1.5`).
- Chaque chunk commence par : `Aircraft: … | Phase: …`, puis `Synopsis: …`, puis `Narrative: …`.
- Identifiant : `asrs-<ACN>-<index>` ; empreinte SHA-256 du texte ; date d'ingestion.

| Taille testée | Chunks | Tokens moyens | Recall@5 (avec M3) |
|---|---|---|---|
| 250 | .... | .... | .... |
| 350 | 15 723 (61 % des rapports tiennent en 1 chunk) | 257 (max 348) | .... |
| 450 | .... | .... | .... |

**Taille retenue : ....** (à figer avant de finir les 25 questions du Golden Dataset).

## 6. Indexation Qdrant (`python -m ingestion.index_qdrant`)

- Collection `aerosafe_chunks`, vecteurs 384, distance Cosine, HNSW (m = 16, ef_construct = 100).
- Index de payload : `flight_phase`, `aircraft`, `date`, `acn`.
- ID d'un point = `uuid5(chunk_id)` : relancer le script ne crée pas de doublon.
- Payload à plat : `chunk_id`, `text`, `acn`, `source`, `date`, `aircraft`, `flight_phase`, `anomaly`, `chunk_index`, `sha256`, `ingested_at` (à valider avec M2 dans `docs/contrats.md`).
- Pour les questions, M2 doit ajouter le préfixe bge : `Represent this sentence for searching relevant passages: `.

| Étape | Rapports | Chunks | Points Qdrant | Durée |
|---|---|---|---|---|
| S2 | 1 000 | .... | .... | .... |
| S3 | 5 000 | .... | .... | .... |
| S6 | 20 000 | .... | .... | .... |

## 7. Limites (à dire au jury)

- Les rapports sont **volontaires et non vérifiés** : on parle de « facteurs rapportés », jamais de « causes prouvées ».
- Le nombre de rapports **n'est pas** la fréquence réelle des incidents : on dit « les rapports augmentent », jamais « les incidents augmentent ».
- Les rapports sont anonymisés (noms retirés, aéroports parfois masqués par `ZZZ`) : on ne cherche jamais à identifier une personne.
- Source citée partout (README, interface, rapport) : NASA ASRS.

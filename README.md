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

---

# AeroSafe AI — partie M4 : Back-end & DevOps

La documentation détaillée du backend se trouve dans [`docs/backend.md`](docs/backend.md).

## Architecture Backend

```text
backend/app/
  main.py                 FastAPI, lifespan, CORS, X-Request-ID, /health
  api/
    deps.py               Dépendances FastAPI (settings, session DB, RAGService)
    chat.py               POST /api/v1/chat/stream (SSE), POST /api/v1/chat/sync
    history.py            GET /api/v1/history, CRUD /api/v1/conversations
    feedback.py           POST /api/v1/feedback, GET /api/v1/feedback/{query_id}
  core/
    config.py             Pydantic Settings (.env, validation prod, CORS strict)
    database.py           SQLAlchemy 2.0 async + asyncpg + healthcheck
    logging.py            Logs structurés avec masquage des secrets
    exceptions.py         Handlers HTTP JSON centralisés sans stack trace
  models/tables.py        incidents, conversations, messages, session_queries,
                          cited_chunks, audit_logs, feedbacks
  schemas/                DTOs Pydantic v2 (extra="forbid")
  services/
    bm25.py               Recherche lexicale BM25 (M2)
    dense.py              Recherche dense Qdrant + scores + erreurs
    fusion.py             Reciprocal Rank Fusion (M2)
    retrieval.py          HybridRetriever unifié (BM25 + Dense + RRF + filtres)
    llm.py                Interface async compatible OpenAI (Groq, OpenAI, Ollama)
    rag.py                RAGService (contexte, prompt anti-injection, citations, refus)
    persistence.py        CRUD asynchrone, transactions et rollback
```

## Endpoints principaux

| Méthode | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Statut API, PostgreSQL, Qdrant, retrieval et LLM |
| `POST` | `/api/v1/chat/stream` | Réponse RAG en streaming SSE (UTF-8 JSON) |
| `POST` | `/api/v1/chat/sync` | Réponse RAG complète en JSON |
| `GET` | `/api/v1/history?limit=10&offset=0` | Historique paginé des requêtes RAG |
| `POST/GET/DELETE` | `/api/v1/conversations` | Création, liste, détail, ajout de message et suppression |
| `POST/GET` | `/api/v1/feedback` | Avis utile / pas utile rattaché à `query_id` ou `message_id` |

Collection de requêtes prête à l'emploi : [`api_tests.http`](api_tests.http).

## Streaming SSE (Contrat C)

Chaque événement est envoyé sous forme `data: <JSON UTF-8>\n\n` (avec `X-Accel-Buffering: no`) :

- `status` : état d'avancement (`{"type": "status", "message": "..."}`).
- `sources` : citations numérotées envoyées **avant** les tokens (`{"type": "sources", "citations": [...]}`).
- `token` : morceau de réponse générée (`{"type": "token", "content": "..."}`).
- `done` : fin de génération + télémétrie (`session_id`, `query_id`, `refused`, `confidence`, `ttft_ms`, `total_latency_ms`, `latencies`).
- `error` : erreur structurée sans stack trace (`{"type": "error", "code": "...", "status_code": 422|503|500, "message": "..."}`).

## Démarrage et Docker Compose

```bash
cp .env.example .env          # renseigner POSTGRES_*, QDRANT_*, CORS_ORIGINS, LLM_*
docker compose up --build -d  # postgres + qdrant + backend (utiliser APP_PORT=8002 si 8000 est occupé)
docker compose ps             # vérifier le statut healthy

# Production
docker compose -f docker-compose.prod.yml up --build -d
```

En local sans conteneur backend :

```bash
pip install -r requirements-backend.txt -r requirements-dev.txt
uvicorn app.main:app --app-dir backend --reload --host 0.0.0.0 --port 8000
```

Documentation interactive Swagger : `http://localhost:8000/docs`.

## Tests et qualité (CI)

```bash
python -m pytest backend/tests -v                        # exécution rapide sans coverage
pytest -v --cov=backend/app --cov-fail-under=80          # suite complète + seuil 80 %
ruff check backend/app backend/tests
mypy backend/app
```

> **Note sur les variables LLM** : `LLM_BASE_URL`, `LLM_API_KEY` et `LLM_MODEL` ne sont jamais versionnées. Tant qu'elles sont absentes du `.env`, `/health` affiche `llm.status = "unconfigured"` et les appels nécessitant une génération renvoient une erreur explicite `llm_not_configured`.

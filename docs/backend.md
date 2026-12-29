# AeroSafe AI — Documentation Backend (M4)

Ce document décrit uniquement le périmètre **M4 — Back-end & DevOps** du projet AeroSafe AI.

> **Source des données** : NASA ASRS (*rapports volontaires, anonymisés et non vérifiés*). Ne remplace pas une analyse de sécurité officielle.

---

## 1. Architecture

```text
backend/
  app/
    main.py                 # Application FastAPI, lifespan, CORS, middleware X-Request-ID, /health
    api/
      deps.py               # Dépendances FastAPI (settings, DB session, RAGService)
      chat.py               # POST /api/v1/chat/stream (SSE) et POST /api/v1/chat/sync
      history.py            # GET /api/v1/history et CRUD /api/v1/conversations
      feedback.py           # POST /api/v1/feedback et GET /api/v1/feedback/{query_id}
    core/
      config.py             # Configuration validée via Pydantic Settings (.env)
      database.py           # SQLAlchemy 2.0 async engine, sessions, init_models, health check
      logging.py            # Logs structurés avec masquage des secrets
      exceptions.py         # Hiérarchie AeroSafeError + handlers HTTP centralisés (JSON sans stack trace)
    models/
      tables.py             # Modèles SQLAlchemy : incidents, conversations, messages,
                            # session_queries, cited_chunks, audit_logs, feedbacks
    schemas/
      common.py             # HealthResponse
      chat.py               # Filters, QueryRequest (extra="forbid"), CitationResponse, ChatSyncResponse
      history.py            # Schémas paginés pour l'historique et les conversations
      feedback.py           # FeedbackCreate, FeedbackRead
    services/
      bm25.py               # (Existant M2, préservé) Recherche lexicale BM25
      dense.py              # (Enrichi rétrocompatible) Recherche dense Qdrant + scores + erreurs
      fusion.py             # (Existant M2, préservé) Reciprocal Rank Fusion (RRF)
      retrieval.py          # Service unifié HybridRetriever (BM25 + Dense + RRF + filtres)
      llm.py                # Interface async OpenAI-compatible (Groq, OpenAI, Ollama, etc.)
      rag.py                # RAGService modulaire (contexte, prompt sécurisé, citations, refus, stream)
      persistence.py        # Opérations CRUD async + transactions + rollback
  tests/                    # Tests unitaires et d'intégration pytest (mocks, SQLite async)
```

---

## 2. Installation locale

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements-backend.txt -r requirements-ingestion.txt -r requirements-dev.txt
```

Copier `.env.example` vers `.env` et renseigner les valeurs locales (ne jamais commiter `.env`).

---

## 3. Variables d'environnement

| Variable | Défaut | Rôle |
|---|---|---|
| `APP_ENV` | `development` | `development`, `staging`, `production`, `test` |
| `APP_PORT` | `8000` | Port HTTP exposé par Uvicorn / Docker |
| `LOG_LEVEL` | `INFO` | Niveau de log (`DEBUG`..`CRITICAL`) |
| `CORS_ORIGINS` | `http://localhost:3000` | Origines autorisées (séparées par `,`). **`*` interdit en `production`.** |
| `POSTGRES_DB` / `USER` / `PASSWORD` / `HOST` / `PORT` | `aerosafe` / `localhost:5433` | Connexion PostgreSQL 16 |
| `DATABASE_URL` | *(calculé)* | URL SQLAlchemy async explicite (`postgresql+asyncpg://...`) |
| `DB_AUTO_INIT` | `true` | Crée les tables manquantes au démarrage (`create_all`, idempotent) |
| `QDRANT_URL` | `http://localhost:6333` | Endpoint HTTP Qdrant |
| `QDRANT_COLLECTION` | `aerosafe_chunks` | Collection attendue (384 dims, Cosine, produite par M1) |
| `QDRANT_API_KEY` | *(vide)* | Clé API Qdrant optionnelle |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Modèle FastEmbed identique à M1 |
| `CHUNKS_PATH` | `data/processed/chunks.jsonl` | Corpus JSONL (Contrat A) pour BM25 et enrichissement |
| `RRF_K` | `60` | Paramètre de lissage RRF |
| `RETRIEVAL_TOP_K_PER_METHOD` | `20` | Candidats par méthode avant fusion RRF |
| `REFUSAL_THRESHOLD` | `0.30` | Seuil de refus provisoire si la pertinence est insuffisante |
| `LLM_BASE_URL` | *(vide)* | URL de base compatible OpenAI (ex. `https://api.groq.com/openai/v1`) |
| `LLM_API_KEY` | *(vide)* | Clé secrète du fournisseur LLM (jamais dans Git) |
| `LLM_MODEL` | *(vide)* | Identifiant du modèle (ex. `openai/gpt-oss-120b`) |
| `LLM_TIMEOUT_SECONDS` | `30.0` | Timeout HTTP pour le streaming LLM |
| `COMPLETE_YEARS` | `2021,2022` | Années complètes vérifiées par M1 |

> **Sans `LLM_BASE_URL`, `LLM_API_KEY` et `LLM_MODEL`**, le backend démarre proprement (`llm.status = "unconfigured"` sur `/health`), la recherche hybride et les refus fonctionnent, et tout appel nécessitant une génération LLM renvoie une erreur explicite `llm_not_configured` (HTTP 503 ou événement SSE `error`).

---

## 4. Démarrer le backend

### En local (avec PostgreSQL et Qdrant dans Docker)

```bash
docker compose up -d postgres qdrant
uvicorn app.main:app --app-dir backend --reload --host 0.0.0.0 --port 8000
```

Documentation Swagger interactive : `http://localhost:8000/docs`.

---

## 5. Base de données PostgreSQL

Le projet n'utilise pas encore Alembic ; l'initialisation sûre et idempotente repose sur `DatabaseManager.init_models()` (`Base.metadata.create_all`) exécuté au démarrage quand `DB_AUTO_INIT=true`.

Tables créées (alignées sur le cahier des charges ch. 7.5) :
- `incidents` : fiches structurées ASRS (alimentée par M1 depuis `data/processed/incidents_clean.jsonl`).
- `conversations` : sessions de chat (`id` UUID, `title`, `created_at`, `updated_at`).
- `messages` : historique conversationnel (`role` in `user|assistant|system`, `content`).
- `session_queries` : requêtes/réponses RAG et télémétrie (`ttft_ms`, `total_latency_ms`, `confidence`, `refused`, `missing_citations`, `invalid_citations`).
- `cited_chunks` : extraits cités rattachés à une `session_query`.
- `audit_logs` : suivi du modèle et coûts éventuels.
- `feedbacks` : avis utilisateur (`useful: bool`, `comment`), lié à `query_id` et/ou `message_id`.

---

## 6. Configuration Qdrant

- Image attendue : `qdrant/qdrant:v1.9.0` (client `qdrant-client>=1.9,<1.10`).
- Collection attendue : `aerosafe_chunks`, vecteurs **384 dimensions**, distance **Cosine**, index payload sur `flight_phase`, `aircraft`, `date`, `acn`.
- Modèle d'embedding : `BAAI/bge-small-en-v1.5` via FastEmbed avec le préfixe `Represent this sentence for searching relevant passages: `.

---

## 7. Endpoints API

| Méthode | URL | Description |
|---|---|---|
| `GET` | `/health` | Statut API, PostgreSQL, Qdrant (collection + nb de points), retrieval et LLM |
| `POST` | `/api/v1/chat/stream` | Réponse RAG en streaming SSE (UTF-8 JSON), persistée avant `done` |
| `POST` | `/api/v1/chat/sync` | Réponse RAG complète en un seul JSON |
| `GET` | `/api/v1/history` | Historique paginé des requêtes RAG (`limit`, `offset`, `session_id`) |
| `POST` | `/api/v1/conversations` | Crée une conversation |
| `GET` | `/api/v1/conversations` | Liste paginée des conversations |
| `GET` | `/api/v1/conversations/{conversation_id}` | Détail d'une conversation et de ses messages |
| `POST` | `/api/v1/conversations/{conversation_id}/messages` | Ajoute un message à une conversation |
| `DELETE` | `/api/v1/conversations/{conversation_id}` | Supprime une conversation (cascade) |
| `POST` | `/api/v1/feedback` | Enregistre un avis `useful` / `comment` (lié à `query_id` ou `message_id`) |
| `GET` | `/api/v1/feedback/{query_id}` | Liste les avis associés à une requête |

### Exemple `POST /api/v1/chat/stream`

```bash
curl -N -X POST http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What factors were reported in TCAS RA events?", "top_k": 5, "filters": {"flight_phase": "Final Approach"}}'
```

### Format des événements SSE (Contrat C)

Chaque événement est émis sous forme `data: <JSON UTF-8>\n\n` avec un champ `type` :

```json
{"type": "status", "message": "Hybrid search in progress..."}
{"type": "sources", "citations": [{"index": 1, "chunk_id": "asrs-123-0", "acn": "123", "text": "...", "score": 0.87, "date": "2021-06", "aircraft": "B737-800", "flight_phase": "Final Approach", "source_url": "https://asrs.arc.nasa.gov/search/database.html"}]}
{"type": "token", "content": "Reported "}
{"type": "done", "session_id": "...", "query_id": 1, "refused": false, "confidence": 0.87, "best_score": 0.87, "missing_citations": false, "invalid_citations": [], "ttft_ms": 142.3, "total_latency_ms": 620.5, "latencies": {"bm25_ms": 4.2, "dense_ms": 18.7, "fusion_ms": 0.1, "search_ms": 23.0, "llm_ms": 597.0}}
```

En cas d'erreur pendant le flux :

```json
{"type": "error", "code": "llm_timeout", "status_code": 503, "message": "LLM request timed out."}
```

### Format standardisé des erreurs HTTP

```json
{"error": {"code": "validation_error", "message": "Invalid request payload or parameters.", "status_code": 422, "timestamp": "...", "request_id": "..."}}
```

---

## 8. Tests et qualité

```bash
pytest -v --cov=backend/app --cov-fail-under=80
ruff check backend/app backend/tests
ruff format --check backend/app backend/tests
mypy backend/app
```

Les tests utilisent des mocks et SQLite asynchrone (`aiosqlite`) : aucune clé API ni service externe n'est requis.

---

## 9. Docker

```bash
# Développement (postgres + qdrant + backend)
docker compose up --build -d
docker compose ps

# Production (variables obligatoires vérifiées, read_only + tmpfs + user 10001)
docker compose -f docker-compose.prod.yml up --build -d
```

- Image multi-stage basée sur `python:3.11-slim` sans `requirements-dev.txt` ni PyTorch.
- Exécution non-root (`USER 10001:10001`).
- Cache des modèles FastEmbed/HF stocké dans le volume `model_cache`.
- Healthcheck Python intégré (sans `curl`).

---

## 10. Limites connues

- **Provider LLM** : aucune clé API n'est fournie dans le dépôt ; configurer `LLM_BASE_URL`, `LLM_API_KEY` et `LLM_MODEL` dans `.env` pour activer la génération réelle.
- **Intégration M2** : le moteur complet de M2 (`origin/fix/m2-audit`, `rag_engine.py` + reranker Cross-Encoder) n'est pas encore fusionné dans `main`. Le présent backend expose `RAGService` conforme au même contrat SSE (`docs/contrat-rag.md`) pour permettre le branchement immédiat.
- **Données locales** : la collection Qdrant `aerosafe_chunks` et le fichier `data/processed/chunks.jsonl` doivent être générés par M1 (`python -m ingestion.chunk` puis `python -m ingestion.index_qdrant`).
- **Migrations** : Alembic n'est pas installé ; les évolutions de schéma futures nécessiteront l'ajout d'Alembic avant la mise en production finale.

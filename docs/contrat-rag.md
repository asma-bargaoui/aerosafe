# Contrat du moteur RAG (M2)

Ce que M1, M3, M4 et M5 doivent savoir pour utiliser le moteur. Décrit le code de la branche `fix/m2-audit`.

## 1. Pour M4 : démarrer et appeler le moteur

### Au démarrage de l'API (une seule fois)

```python
from qdrant_client import QdrantClient
from app.services.factory import build_engine
from app.services.rag_engine import set_engine

client = QdrantClient(url="http://qdrant:6333")   # ou path="..." en local
engine = build_engine(client, "data/processed/chunks.jsonl")
await engine.warm_up()      # charge les modèles avant la première question
set_engine(engine)
```

- L'API ferme `client` à l'arrêt.
- Le fichier d'extraits et l'index Qdrant doivent venir de la **même** ingestion. Collection : `aerosafe_chunks`.
- En mode local (`path=`), un seul programme à la fois peut ouvrir la base.

### Variables d'environnement

| Variable | Exemple |
|---|---|
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` |
| `LLM_MODEL` | `openai/gpt-oss-120b` |
| `LLM_API_KEY` | Secret, jamais dans Git |

**Quota :** mesuré le 26 décembre 2026, le compte gratuit Groq limite
gpt-oss-120b à 100 requêtes par jour. Au-delà, le LLM répond par une
erreur 429. À partager entre le développement, l'évaluation et la démo.

### À chaque question

```python
from app.services.rag_engine import query_rag

async for event in query_rag(query, filters=None, top_k=5):
    ...   # un dictionnaire par événement, à envoyer en SSE
```

### Filtres

| Clé | Type | Règle |
|---|---|---|
| `flight_phase` | texte | Phase entière, sans tenir compte des majuscules |
| `aircraft` | texte | Une partie du nom suffit (`B737`) |
| `year_min`, `year_max` | entier | Années incluses |

`None`, un texte vide ou une clé absente veulent dire « pas de filtre ». Plusieurs filtres se cumulent.

### Erreurs à gérer

| Erreur | Cause | Réponse conseillée |
|---|---|---|
| `ValueError`, avant tout événement | Filtre invalide | HTTP 422 |
| `RuntimeError` | Moteur non démarré, ou index différent des extraits | HTTP 503, ou événement d'erreur si le flux a commencé |
| Erreur du LLM (délai, quota, réseau) | Service LLM indisponible, **après** l'événement `sources` | Événement d'erreur dans le flux |

`query_rag` est un générateur : l'erreur de filtre n'apparaît qu'à la lecture du premier événement. Pour la détecter avant d'ouvrir le flux :

```python
from app.services.filters import resolve_filters
resolve_filters(filters or {}, [])   # lève ValueError si un filtre est invalide
```

Le moteur n'envoie pas lui-même d'événement d'erreur : c'est à l'API de le faire.

## 2. Pour M4 et M5 : les événements

Ordre : `status`, `status`, `sources`, un ou plusieurs `token`, puis `done`.

```json
{"type": "status", "message": "Recherche hybride..."}
{"type": "sources", "citations": [ ... ]}
{"type": "token", "content": "The crew "}
{"type": "done", "refused": false, "confidence": 0.81, "...": "..."}
```

### Une citation

| Champ | Contenu |
|---|---|
| `index` | Numéro utilisé dans la réponse : `1` correspond à `[1]` |
| `chunk_id`, `acn` | Identifiants de l'extrait et du rapport |
| `text` | Texte de l'extrait |
| `score` | Pertinence, de 0 à 1 |
| `date`, `aircraft`, `flight_phase` | Peuvent être `null` ; `flight_phase` peut devenir une liste |
| `sha256`, `ingested_at` | Traçabilité |
| `source_url` | Page de recherche ASRS si l'extrait n'a pas sa propre adresse |

### L'événement `done`

| Champ | Sens |
|---|---|
| `refused` | Vrai si les rapports ne suffisent pas. Le LLM n'est alors pas appelé |
| `confidence` | Moyenne des scores des sources, 0 en cas de refus. **Ce n'est pas la probabilité que la réponse soit vraie** |
| `best_score` | Meilleur score trouvé, même en cas de refus |
| `missing_citations` | Vrai si la réponse ne cite aucune source valide |
| `invalid_citations` | Numéros cités qui n'existent pas |
| `ttft_ms`, `total_latency_ms` | Temps du premier mot et temps total |
| `latencies` | `search_ms`, `rerank_ms`, `llm_ms` |

### Affichage conseillé (M5)

- `refused` : afficher le message de refus, sans panneau de sources.
- `missing_citations` ou `invalid_citations` non vide : afficher « Réponse à vérifier ».
- La réponse peut contenir du Markdown. Ne jamais afficher son HTML brut.
- Garder les filtres choisis côté interface : le moteur ne les renvoie pas.

## 3. Pour M1 : les données attendues

| Champ | Règle |
|---|---|
| `chunk_id` | Unique, identique dans le JSONL et dans Qdrant |
| `text` | Texte de l'extrait |
| `metadata.acn` | Sert à limiter à 2 extraits par rapport |
| `metadata.date` | Commence par l'année, comme `2021-01` |
| `metadata.aircraft` | Texte, ou absent |
| `metadata.flight_phase` | Texte (`Cruise; Climb`) ou liste, ou absent |

- Dans Qdrant, ces champs sont à plat, sans `metadata`.
- Le champ `year` n'est pas nécessaire : l'année est lue dans `date`.
- Une valeur absente doit être vide, pas le texte `nan`.
- Après chaque nouvelle ingestion, il faut refaire l'index.

## 4. Pour M3 : l'évaluation

Questions déjà utilisées pendant le développement. **Elles ont servi à régler le moteur : l'évaluation a besoin de nouvelles questions.**

| Question | Rapports attendus |
|---|---|
| What caused the crew to report a strange odor? | 1780240. La réponse doit dire que la cause n'est pas identifiée |
| Which reports describe aircraft responding to a TCAS resolution advisory? | 1780553. Ne pas dire que le contrôleur a donné les RA |
| near mid-air collision | 1781462, 1781502, 1781549 |
| traffic alert during approach | 1781462, 1781538. Faiblesse connue : réponses souvent inexactes |
| ground proximity warning during approach | 1781440 |
| auxiliary power unit problem | 1780946, 1780986 |

Questions à refuser : `best chocolate cake recipe`, `What is the salary of an air traffic controller?`, `How do I repair a bicycle tire?`

À mesurer :
- **Recherche :** le rapport attendu est-il dans les sources, et à quel rang ?
- **Refus :** bonnes questions refusées et questions hors sujet acceptées, selon `best_score`. Le seuil actuel, 0,30, est **provisoire**.
- **Réponse :** fidélité (cible 0,85) et citations. Une citation valide ne prouve pas que la phrase est vraie.
- **Sécurité :** les pièges de `backend/scripts/check_injection.py`.

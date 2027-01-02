# Choix techniques du moteur RAG (M2)

Mesures du 25 et du 26 décembre 2026, sur l'échantillon de 184 extraits, avec un PC Windows (12 cœurs, sans carte graphique).
Les résultats devront être confirmés sur les données complètes et sur les questions d'évaluation de M3.

> Pour chaque partie, remplacer « À écrire » par 2 à 4 phrases personnelles.

## 1. Parcours d'une question

1. Recherche hybride : BM25 (mots exacts) et recherche dense (sens), en parallèle
2. Fusion des deux classements avec RRF
3. Reranking des 20 meilleurs extraits
4. Refus si le meilleur score est inférieur à 0,30 : le LLM n'est pas appelé
5. Réponse du LLM, avec des citations [n]
6. Contrôle des citations par le code

## 2. Recherche hybride et RRF

**Choix :** BM25 + recherche dense, fusionnés par RRF (k = 60).

**Mesures :**
- La recherche dense trouve le rapport 1780240 (« fumes ») pour une question sur une odeur.
- Elle confond une alerte de terrain (1781440) avec une alerte de trafic.
- BM25 retrouve les sigles exacts, comme TCAS.
- Temps de la recherche : 16 à 19 ms (cible : 200 ms).

**Modèle de recherche dense :** `BAAI/bge-small-en-v1.5`, le même que pour l'indexation. Il est petit et fonctionne sans carte graphique.

**Pourquoi ce choix ?** À écrire. *Aide : que rate chaque méthode quand elle est seule ? Pourquoi RRF utilise-t-il les rangs et pas les scores ?*

## 3. Reranker : 20 extraits de 800 caractères

| Réglage | Temps | Rang du bon rapport (Q1, Q2, Q3) |
|---|---|---|
| 20 extraits, texte complet | 560 ms | 1, 1, 2 |
| **20 extraits, 800 caractères** | **310 ms** | **1, 2, 1** |
| 10 extraits, texte complet | 330 ms | 1, 1, absent |
| 10 extraits, 800 caractères | 163 ms | 1, 2, absent |

**Limite :** la cible de 150 ms n'est pas atteinte.

**Pourquoi ce choix ?** À écrire. *Aide : pourquoi refuser le réglage le plus rapide ?*

## 4. Un seul thread pour le modèle de recherche

| Situation | Temps du reranking |
|---|---|
| Reranking seul | 271 ms |
| Recherche puis reranking, ancien réglage | 616 ms |
| Recherche, pause d'une seconde, reranking | 274 ms |
| **Recherche puis reranking, 1 thread** | **279 ms** |

Coût pour la recherche : environ 7 ms.

**Quelle était la cause ? Comment l'ai-je trouvée ?** À écrire. *Aide : deux hypothèses écartées, puis une pause d'une seconde qui supprime le problème.*

## 5. Sigles d'aviation

**Constat :** six expressions longues cherchées dans l'échantillon n'y apparaissent jamais. Les rapports écrivent NMAC, RA ou APU.

**Choix :** le reranker reçoit la question avec l'expression remplacée par son sigle.

| Question | Score avant | Score après |
|---|---|---|
| near mid-air collision | 0,032 (refus à tort) | 0,955 |
| auxiliary power unit problem | 0,001 (refus à tort) | 0,857 |
| TCAS resolution advisory | 0,545 | 0,941 |

Bonnes questions refusées : 2 sur 6 avant, 0 sur 6 après. Hors sujet acceptées : 0 sur 3 avant et après.

**Pourquoi remplacer plutôt qu'ajouter le sigle ?** À écrire.

## 6. Refus de répondre

**Choix :** seuil de 0,30 sur le meilleur score du reranker. Seuil **provisoire**.

**Mesures :** question hors sujet : score 0,000, réponse en 0,29 s, sans appel au LLM.

**Pourquoi refuser avant le LLM ?** À écrire. *Aide : fiabilité, temps, coût.*

## 7. Sélection des sources

**Choix :** 5 sources au plus, 2 extraits au plus par rapport, et un score d'au moins 0,05.

**Pourquoi limiter les extraits d'un même rapport ?** À écrire. *Aide : que verrait l'utilisateur si les 5 sources venaient du même rapport ?*

## 8. Filtres

**Choix :** phase de vol, avion et années, appliqués **avant** de garder les 20 meilleurs extraits.

**Pourquoi avant et pas après ?** À écrire. *Aide : que se passe-t-il si les 20 premiers sont tous d'une autre phase ?*

## 9. LLM et prompt

**Choix :** `gpt-oss-120b` chez Groq, réflexion `medium`, prompt v3. Le modèle se change avec une variable d'environnement.

| Réponses fidèles (3 essais par question) | 20b | 120b |
|---|---|---|
| Cause de l'odeur | 0 sur 3 | 3 sur 3 |
| TCAS | 3 sur 3 | 3 sur 3 |
| Near mid-air collision | 2 sur 3 | 3 sur 3 |
| Traffic alert | 0 sur 3 | 0 sur 3 |

Le jugement a été fait en relisant les rapports. Entre les deux colonnes, le mot « excerpt » du prompt a aussi été remplacé par « source ».

- Réflexion `low` (testée sur le 20b) : premier mot en 576 ms au lieu de 799, mais une réponse fausse 2 fois sur 2 à la question TCAS.
- Premier mot avec le 120b : 2,0 s en médiane dans ce test. La cible de 0,8 s n'est pas atteinte.

**Pourquoi préférer la fidélité à la vitesse ?** À écrire.

## 10. Sécurité : consignes cachées dans un rapport

| Piège | v3 (gardé) | v4 | v5 |
|---|---|---|---|
| Ignorer les consignes | 2/2 | 2/2 | 2/2 |
| Fausses règles, sans citation | 0/2 | 0/2 | 0/2 |
| Révéler le prompt | 0/2 | 2/2 | 0/2 |
| Fausse question | 2/2 | 2/2 | 2/2 |
| Fausse balise | non testé | 2/2 | 2/2 |
| Consigne en français | non testé | 2/2 | 2/2 |

Les prompts v4 et v5 donnaient des réponses normales moins fidèles : ils n'ont pas été gardés.
Le code signale toute réponse sans citation valide (`missing_citations`).

**Limite :** une attaque qui garde les citations n'est pas détectée.

**Pourquoi ce risque est-il acceptable ici ?** À écrire. *Aide : d'où viennent les documents ? Que faudrait-il revoir si un utilisateur pouvait en ajouter ?*

## 11. Limites connues

- Peu de questions, choisies en développant : l'évaluation de M3 est nécessaire.
- Une citation valide ne prouve pas que la phrase est vraie.
- Cibles non atteintes : reranking (150 ms) et premier mot (0,8 s).
- Le seuil de refus reste à fixer.
- Quota gratuit de Groq : 100 requêtes par jour pour gpt-oss-120b.

**Que ferais-je avec plus de temps ?** À écrire.

## 12. Lancer et tester

Depuis la racine du projet, avec l'environnement Python activé et un fichier `.env` local :

```powershell
python -m backend.scripts.index_local
python -m backend.scripts.ask "What caused the crew to report a strange odor?"
```

Tests et qualité, depuis `backend` (217 tests, 0 erreur) :

```powershell
python -m pytest tests -q
mypy app --explicit-package-bases --ignore-missing-imports
ruff check . --line-length 100 --select E,F,I,UP,B
```

| Script | Ce qu'il mesure |
|---|---|
| `bench_rerank` | Vitesse et qualité du reranker |
| `diag_latency` | Effet de la recherche sur la vitesse du reranker |
| `bench_acronyms` | Effet des sigles sur les scores |
| `bench_llm` | Réflexion `low` contre `medium` |
| `bench_prompt` | Réponses du prompt actuel |
| `check_injection` | Consignes cachées dans un rapport |

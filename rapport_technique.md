# Rapport technique – Assistant intelligent de recommandation d'événements culturels

*Les chiffres viennent des scripts et des fichiers du projet ; la source est indiquée entre parenthèses.*

---

## 1. Objectif du projet

### Contexte
L'entreprise technologique Puls-Events développe une plateforme de recommandations culturelles personnalisées. En tant que data scientist freelance, j'ai été missionnée pour livrer un **POC (preuve de concept)** de chatbot. Ce chatbot répond aux questions des utilisateurs sur les événements culturels à venir, à partir des données de l'API OpenAgenda. Il est exposé via une API utilisable par les équipes produit et marketing.


### Problématique
Un LLM seul ne connaît pas les événements de la semaine prochaine : il n'a pas ces données et peut inventer des réponses (hallucinations). Un moteur de recherche classique par mots-clés, lui, ne comprend pas une question comme « que faire avec un enfant de 6 ans ? ».

Un système **RAG** (Retrieval-Augmented Generation) combine les deux :
1. il **cherche** les événements les plus proches du sens de la question dans une base vectorielle ;
2. il **demande** au LLM de répondre en langage naturel, **uniquement** à partir de ces événements.

Pour le métier, cela donne trois avantages :
- des réponses fondées sur les vraies données ;
- des sources citées (titre et lien OpenAgenda) ;
- une base qui se met à jour sans réentraîner de modèle.

**En une phrase, pour un public non technique :** « Le chatbot lit d'abord notre agenda, comme un bibliothécaire qui sort les bonnes fiches, puis rédige une réponse à partir de ces fiches seulement. »

### Objectifs du POC

L’objectif est de démontrer aux équipes produit et marketing que notre plateforme peut intégrer un chatbot capable de répondre aux questions des utilisateurs en s’appuyant sur les données d’événements disponibles via l’API Open Agenda.




- **Faisabilité technique :** une chaîne complète et reproductible (collecte → nettoyage → index → recherche → génération → API → Docker).
- **Valeur métier :** des recommandations d'événements **à venir** uniquement, avec titre, dates, lieu et lien.
- **Performance :** une mesure objective sur un jeu de test annoté, avec recall@5 et Ragas.

### Périmètre
- **Zone géographique :** Paris (`city[]=Paris`).
- **Période :** les événements des 12 derniers mois et à venir (`timings[gte]` = aujourd'hui − 365 jours), comme le demande la consigne (événements de moins d'un an). Le chatbot **ne recommande que** les événements pas encore terminés.
- **Données :** l'agenda OpenAgenda « OpenAgenda en Ile-de-France » (uid 56500817), soit 1 717 événements collectés le 27/11/2026.

---

## 2. Architecture du système

### Schéma global

Le système fonctionne en **deux phases**.

```
 PHASE 1 – PRÉPARATION  (une fois, puis à chaque POST /rebuild)
 ═══════════════════════════════════════════════════════════════

   ┌──────────────────────┐
   │    API OpenAgenda    │
   └──────────┬───────────┘
              │  scripts/fetch_data.py       collecte (1 717 événements)
              ▼
   ┌──────────────────────┐
   │ data/raw/events.json │
   └──────────┬───────────┘
              │  scripts/preprocess.py       nettoyage + découpage
              ▼
   ┌──────────────────────┐
   │  chunks.json         │   (+ events_clean.json)
   └──────────┬───────────┘
              │  scripts/build_index.py      embeddings e5 (vecteurs de 384 nombres)
              ▼
   ┌──────────────────────┐
   │ faiss_index/         │   index sauvegardé sur le disque
   └──────────────────────┘


 PHASE 2 – UTILISATION  (à chaque question)
 ═══════════════════════════════════════════

   ┌─────────────┐   POST /ask    ┌───────────────────────┐
   │ Utilisateur │ ─────────────► │ API FastAPI           │
   │ (Swagger,   │                │ api/main.py           │
   │  curl)      │ ◄───────────── │                       │
   └─────────────┘   réponse +    └───────────┬───────────┘
                     sources                  │ engine.ask(question)
                                              ▼
                                  ┌───────────────────────┐
                                  │ Moteur RAG            │
                                  │ rag/engine.py         │
                                  └───┬───────────────┬───┘
                    1. retrieve()     │               │    2. prompt
                                      ▼               ▼
                          ┌──────────────────┐ ┌──────────────────┐
                          │ FAISS            │ │ Mistral 7B       │
                          │ trouve les 5     │ │ (Ollama)         │
                          │ événements       │ │ rédige la        │
                          │ à venir          │ │ réponse          │
                          └──────────────────┘ └──────────────────┘
```

L'API ne parle ni à FAISS ni à Mistral : elle transmet la question au moteur RAG, qui fait tout. La logique RAG est ainsi séparée de l'API, comme le demande la consigne.

### Schéma UML (diagramme de séquence d'une question)

Le schéma global montre **les pièces** du système ; le diagramme de séquence montre **le déroulé dans le temps** d'une seule question. Chaque colonne est un participant, le temps s'écoule de haut en bas, et chaque flèche est un appel ou une réponse.

```
  Utilisateur        API FastAPI        Moteur RAG            FAISS           Mistral 7B
       │                  │                  │                  │                  │
       │ 1. question      │                  │                  │                  │
       │─────────────────►│                  │                  │                  │
       │                  │ 2. ask(question) │                  │                  │
       │                  │─────────────────►│                  │                  │
       │                  │                  │ 3. cherche       │                  │
       │                  │                  │─────────────────►│                  │
       │                  │                  │ 4. 5 événements  │                  │
       │                  │                  │◄─────────────────│                  │
       │                  │                  │ 5. prompt + 5 événements            │
       │                  │                  │────────────────────────────────────►│
       │                  │                  │ 6. réponse rédigée                  │
       │                  │                  │◄────────────────────────────────────│
       │                  │ 7. réponse       │                  │                  │
       │                  │◄─────────────────│                  │                  │
       │ 8. JSON          │                  │                  │                  │
       │◄─────────────────│                  │                  │                  │
       │                  │                  │                  │                  │
```

| Étape | Détail |
|---|---|
| 1 | L'API vérifie la question : vide, faite d'espaces ou trop longue → erreur **422** |
| 3 | La question est transformée en vecteur (modèle e5). FAISS renvoie les 50 chunks les plus proches, parmi les événements pas encore terminés |
| 4 | Le moteur ne garde qu'un chunk par événement, puis les 5 premiers |
| 5-6 | Mistral reçoit le prompt (consignes + date du jour + 5 événements + question) et rédige la réponse |
| 7-8 | Le moteur puis l'API renvoient `answer`, `sources` (titre + URL) et `contexts`. Si Mistral ne répond pas, c'est l'erreur **503** |

### Les étapes
1. **Données entrantes :** l'API OpenAgenda (`scripts/fetch_data.py`), paginée par curseur.
2. **Prétraitement :** `scripts/preprocess.py` produit une ligne propre par événement, puis des chunks.
3. **Embedding :** `intfloat/multilingual-e5-small` (HuggingFace, en local).
4. **Base vectorielle :** FAISS, sauvegardée dans `faiss_index/`.
5. **Intégration LLM :** LangChain (`langchain_ollama.ChatOllama`) avec Mistral 7B servi par Ollama (`rag/engine.py`).
6. **Exposition :** une API FastAPI (`api/main.py`), conteneurisée avec Docker.

### Technologies utilisées

| Rôle | Outil |
|---|---|
| Langage | Python 3.12 |
| Collecte | requests, python-dotenv |
| Données | pandas |
| Découpage | langchain-text-splitters (`RecursiveCharacterTextSplitter`) |
| Embeddings | sentence-transformers, langchain-huggingface |
| Base vectorielle | faiss-cpu, langchain-community |
| LLM | Ollama + Mistral 7B, langchain-ollama |
| API | FastAPI, Pydantic, Uvicorn |
| Tests | pytest, requests |
| Évaluation | Ragas 0.4.4 |
| Déploiement | Docker |

---

## 3. Préparation et vectorisation des données

### Source de données
- **API :** `https://api.openagenda.com/v2/agendas/56500817/events`
- **Paramètres :**
  - `city[]=Paris` ;
  - `timings[gte]` = date du jour − 365 jours ;
  - `detailed=1`, pour avoir la description longue, les conditions, l'âge, etc. ;
  - `size=100` par page.
- **Pagination :** par curseur `after[]`, avec une limite de sécurité de 50 pages (5 000 événements au maximum).
- **Clé API :** lue dans `.env` (`OPENAGENDA_API_KEY`), jamais écrite dans le code.

### Nettoyage
**Méthode** (`preprocess.py`) :
- `flatten_event` aplatit chaque événement en une ligne et ne garde que les champs utiles (titre, descriptions, mots-clés, conditions, âge, format, statut, dates, lieu, adresse, accès, URL) ;
- `get_text` choisit le texte en français, avec repli sur une autre langue s'il manque ;
- `clean_markdown` nettoie le texte ;
- `format_age` rend l'âge lisible.

**Exemples d'anomalies corrigées :**
- **Markdown et liens dans les descriptions** (`[texte](url)`, `**gras**`, URL nues) : ils sont remplacés par le texte seul, sinon ils polluent les embeddings.
- **Champs multilingues** (`{"fr": ..., "en": ...}`) : on prend le français, et on se replie sur une autre langue s'il manque.
- **Codes techniques** (`attendanceMode`, `status`) : ils sont traduits en texte (« Sur place », « Programmé »).
- **Âge** (`{"min": 6, "max": 99}`) : il est transformé en « 6 - 99 ans ».

Ces règles sont vérifiées par les tests unitaires de `tests/test_preprocess.py`.

### Chunking
- **Pourquoi découper :** certaines descriptions sont très longues (plusieurs milliers de caractères). Un seul vecteur pour tout le texte « dilue » le sens, et le modèle e5 ne lit que 512 tokens au maximum.
- **Taille choisie :** 1 000 caractères de description par chunk, avec un chevauchement de 150 (`RecursiveCharacterTextSplitter`), plus l'en-tête. Le chevauchement évite de couper une information en deux.
- **En-tête répété :** chaque chunk commence par un en-tête (Titre, Dates, Lieu, Format, Statut, Tarif / conditions, Âge, Accès, Mots-clés), suivi du morceau de « Résumé » et « Description ». Un morceau pris isolément sait ainsi de quel événement il parle, et le LLM a toujours les infos pratiques.
- **Volume :** 1 717 événements donnent 3 256 chunks.
- **Vérification de la taille :** mesuré avec le tokenizer du modèle sur les 3 256 chunks : environ 3,6 caractères par token en moyenne, médiane de 227 tokens par chunk. Un seul chunk dépasse 512 tokens (524) : sa fin est ignorée par le modèle, ce qui est négligeable.

### Embedding
- **Modèle :** `intfloat/multilingual-e5-small`, en local, sans API payante.
- **Pourquoi e5 et pas Mistral pour les vecteurs :** le projet utilise deux modèles, chacun pour un rôle. e5 transforme les textes en vecteurs (recherche) ; Mistral 7B rédige la réponse (génération). Mistral propose un modèle d'embedding (`mistral-embed`), mais il passe par l'API payante de Mistral : chaque texte serait envoyé à un service externe, avec une clé. e5 est gratuit, tourne en local, est multilingue (donc adapté au français) et reste léger (384 dimensions), ce qui suffit pour 3 256 chunks.
- **Dimension :** 384 (vérifié dans l'index FAISS).
- **Préfixes e5 :** `passage: ` devant les textes indexés, `query: ` devant les questions, comme le recommande le modèle.
- **Normalisation :** les vecteurs sont normalisés (`normalize_embeddings=True`), donc la distance L2 de FAISS classe les résultats comme la similarité cosinus.
- **Batch :** 32 textes par lot (valeur par défaut de sentence-transformers).
- **Format :** des vecteurs `float32` (nombres à virgule sur 4 octets) : 384 × 4 = 1 536 octets par vecteur dans l'index FAISS.

---

## 4. Choix du modèle NLP

### Modèle sélectionné
**Mistral 7B**, exécuté **en local avec Ollama**, et appelé via LangChain (`ChatOllama`, `temperature=0.1`).

### Pourquoi ce modèle

| Critère | Mistral 7B via Ollama |
|---|---|
| Coût | Gratuit. L'API Mistral a renvoyé une erreur **402** (paiement requis) pendant l'exploration |
| Qualité | Correcte en français pour un POC, mais limitée en raisonnement (voir les limites) |
| Compatibilité LangChain | Native (`langchain-ollama`) |
| Confidentialité, hors ligne | Les données restent en local, et la démo ne dépend pas d'internet |

`temperature=0.1` : des réponses plus stables et moins « créatives », ce qui limite les inventions.

### Prompting
Le prompt (`rag/engine.py`) :

```
Tu es l'assistant de Puls-Events. Tu recommandes des événements culturels à Paris.
Nous sommes le {today}.
Réponds en français, uniquement à partir des événements ci-dessous.
Pour chaque événement cité, donne son titre, ses dates et son lieu.
Si aucun événement ne correspond à la question, dis-le simplement.

Événements :
{context}

Question : {question}
Réponse :
```

Structure : un rôle, la date du jour (pour interpréter « ce week-end »), une consigne d'ancrage (« uniquement à partir… »), un format de réponse, un cas « rien ne correspond », puis les 5 contextes et la question.

### Limites du modèle
- **Il restreint souvent sa réponse à la date du jour.** Le prompt contient « Nous sommes le 2026-11-28 » pour qu'il écarte le passé, mais dans **6 réponses sur 13** il reprend cette date comme si la question portait sur ce seul jour : « Il n'y a pas de conférence à l'Hôtel de la Marine le 2026-11-28 », « Le 2026-11-28, il n'y a pas d'événement programmé au Théâtre Mandapa » (alors que les 5 événements reçus sont au Mandapa, en décembre), « activités autour de la photographie le 2026-11-28 », etc. (comptage dans `results.json`).
- Il invente des dates absentes du contexte : pour « ce week-end » (date du jour : samedi 28/11), il écrit « le week-end du 26 au 28 novembre », alors que ces dates n'apparaissent dans aucun des 5 contextes reçus (hallucination ; voir la partie 7).
- Il cite parfois moins d'événements qu'il n'en a reçu de pertinents : pour « enfant de 6 ans », il en cite 1 (Bleuté d'oiselle) alors que 2 des 5 événements reçus étaient attendus ; il oublie la visite-atelier « Pop-up ! ».
- Il ne gère pas le hors-sujet : à « Bonjour, comment ça va ? », il liste des événements au lieu de se présenter.
- Il est lent en local : 37 s en moyenne par question (`results.json`).

---

## 5. Construction de la base vectorielle

### FAISS utilisé
FAISS (Facebook AI Similarity Search) est une librairie qui retrouve très vite les vecteurs les plus proches d'un vecteur question. Ici, l'index est de type **`IndexFlatL2`**, une recherche exacte qui compare la question à tous les vecteurs. Il contient **3 256 vecteurs de dimension 384**. À ce volume, la recherche exacte est instantanée, et un index approximatif n'apporterait rien.


Pour 3 256 vecteurs, le FAISS-CPU (le processeur normal) répond instantanément. Le GPU n'est utile qu'à partir de millions de vecteurs et requiert une carte graphique NVIDIA.

### Stratégie de persistance
*Persistance = sauvegarder l'index sur le disque, pour ne pas recalculer les embeddings à chaque démarrage.*
- **Format :** `FAISS.save_local()` crée deux fichiers dans `faiss_index/` :
  - `index.faiss` (5,0 Mo) contient les vecteurs ;
  - `index.pkl` (4,1 Mo) contient les textes et les métadonnées.
- **Chargement :** `load_index()`, une seule fois au démarrage de l'API.
- **Nommage :** un dossier unique `faiss_index/`, écrasé à chaque reconstruction (`build_index.py` ou `POST /rebuild`). Il n'est pas versionné dans Git : il se régénère par script.

### Métadonnées associées
Pour chaque chunk, on conserve :
- `uid` (identifiant de l'événement) ;
- `title` ;
- `date_range` ;
- `first_date` et `last_date` (dates ISO) ;
- `location_name` ;
- `city` ;
- `url` (lien OpenAgenda) ;
- `chunk_index`.

Elles servent à trois choses :
- **filtrer** : `last_date >= aujourd'hui`, pour n'avoir que des événements à venir ;
- **dédoublonner** : un seul chunk par `uid` ;
- **citer** les sources (titre et URL) dans la réponse.

---

## 6. API et endpoints exposés

### Framework
**FastAPI**. Elle valide automatiquement les entrées avec Pydantic et génère une documentation Swagger sur `/docs`.

### Endpoints

| Endpoint | Rôle |
|---|---|
| `POST /ask` | Reçoit une question et renvoie la réponse et les sources |
| `GET /health` | Vérifie que l'API tourne |
| `GET /metadata` | Décrit la base utilisée : nombre de chunks indexés, date de construction de l'index, ville, modèles. Permet au métier de savoir si les données sont à jour |
| `POST /rebuild` | Reconstruit tout (collecte → nettoyage → index) puis recharge l'index en mémoire. Protégé par l'en-tête `X-API-Key` |

### Format requête / réponse

```bash
curl -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "À quelle heure est la séance « Les Moomins attendent Noël » ?"}'
```

```json
{
  "answer": "La séance « Les Moomins attendent Noël » a lieu le samedi 12 décembre à 15h00.",
  "sources": [{"title": "Ciné famille : Les Moomins attendent Noël", "url": "https://openagenda.com/..."}, "..."],
  "contexts": ["Titre : Ciné famille : Les Moomins attendent Noël\nDates : ...", "..."]
}
```

### Tests effectués
- **Tests unitaires** (`pytest`, 21 tests, tous OK) :
  - la récupération (`test_fetch_data.py`) : la pagination et les filtres (Paris, date) ; l'API OpenAgenda est remplacée par de fausses pages, pour tester sans internet ni clé ;
  - le nettoyage (texte en français, repli de langue, Markdown, âge) ;
  - les données (au moins un événement, pas de doublon, titre présent, à Paris, récents) ;
  - les chunks (en-tête et métadonnées) ;
  - l'index (chaque chunk est indexé, la recherche renvoie des métadonnées) ;
  - la recherche et la génération (`test_engine.py`) : 5 événements différents et pas encore terminés ; le prompt contient la question, la date et les événements ; la réponse revient avec ses sources. Mistral est remplacé par un faux LLM à réponse fixe : on teste notre code, la qualité des réponses est mesurée par l'évaluation (partie 7) ;
  - l'évaluation (`test_evaluation.py`) : chaque question du jeu de test est annotée, chaque titre attendu existe dans les données, le recall@5 est bien calculé.
- **Test fonctionnel** (`api_test.py`, 8 vérifications sur l'API lancée) :
  - 200 sur `/health` et `/metadata` ;
  - 422 pour une question vide, faite d'espaces ou absente ;
  - 401 sur `/rebuild` sans clé ou avec une mauvaise clé ;
  - 200 avec une réponse et des sources pour une vraie question.

  On vérifie la structure, pas le texte exact, car le LLM varie.
- **Docker :** l'image est construite, puis `/health`, `/ask` et `/rebuild` (401) ont été testés dans le conteneur.

### Gestion des erreurs et limitations
- **422 :** la question est vide, faite d'espaces, absente ou dépasse 500 caractères.
- **503 :** le moteur a échoué, par exemple si Ollama ne tourne pas.
- **401 :** la clé de `/rebuild` est absente ou fausse. Elle est comparée avec `secrets.compare_digest`, pour éviter les attaques temporelles.
- **Secrets :** ils sont uniquement dans `.env`, non versionné ; `.env.example` sert de modèle.
- **Limitations :**
  - 15 à 74 s par réponse (`results.json`) ;
  - une requête à la fois ;
  - pas d'historique de conversation (non demandé) ;
  - `/rebuild` est long (collecte et embeddings) et nécessite internet.

---

## 7. Évaluation du système

### Jeu de test annoté
- **13 questions** (`evaluation/test_set.json`), chacune avec une réponse de référence, la liste des événements attendus (`expected_titles`) et une catégorie : thème, thème + date, public, prix, lieu, lieu + type, détail précis, plusieurs séances, événement passé, hors périmètre et hors sujet.
- **Méthode d'annotation :**
  1. Écrire la règle (« un événement à venir accessible à un enfant de 6 ans »).
  2. Chercher large dans `events_clean.json`, avec plusieurs mots-clés (enfant, famille, jeune public, « dès X ans »…), parmi les événements à venir.
  3. Lire chaque description pour vérifier.
  4. Écarter les faux positifs (texte contenant « nourrir son désir d'enfant », âge minimum de 12 ans… alors qu'on cherche un événement pour enfant de 6 ans avec le mot-clé "enfant").
  5. Rédiger la référence **uniquement à partir des données**.

  Chaque titre attendu est vérifié automatiquement : il doit exister dans les données.
- **Date figée au 28/11/2026 :** les événements changent chaque jour. On passe cette date au moteur (`today=EVAL_DATE`) pour que l'évaluation reste reproductible.

### Métriques
- **recall@5** (sans LLM) : la part des événements attendus retrouvés parmi les 5 renvoyés, soit attendus trouvés / min(nombre attendus, 5).
- **Ragas 0.4.4**, avec Mistral 7B comme juge :
  - recherche :
    - `ContextRecall` : les faits de la référence sont-ils dans les contextes ?
    - `ContextPrecision` : les contextes utiles arrivent-ils en premier ?
  - génération :
    - `Faithfulness` : la réponse est-elle appuyée par les contextes ?
    - `FactualCorrectness` en mode précision : ce que dit le chatbot est-il confirmé par la référence ? Le mode précision a été choisi parce que la référence liste **tous** les bons événements, alors que le chatbot n'en cite que 5 au maximum.
- **Lecture manuelle** des 13 réponses.

### Résultats – analyse quantitative
*Source : `evaluation/results.json`.*
- **recall@5 moyen : 68 %**, sur les 10 questions qui ont des événements attendus.
- **Temps moyen : 37 s par question.**
- **Ragas** (juge : Mistral 7B, moyennes sur les questions notées) :

| Étage | Métrique | Score moyen |
|---|---|---|
| Recherche | ContextRecall | 0,60 |
| Recherche | ContextPrecision | 0,67 |
| Génération | Faithfulness | 0,73 (11 questions notées sur 13) |
| Génération | FactualCorrectness (précision) | 0,43 (12 questions notées sur 13) |

**Lecture :** la recherche est correcte, et les réponses restent fidèles au contexte (0,73). En revanche, elles ne sont souvent **pas exactes par rapport à la référence** (0,43). Le problème est donc l'interprétation par le LLM, pas l'invention d'événements. `FactualCorrectness` repère bien l'échec de Mandapa (0,0), là où `Faithfulness` lui met 1,0.

| Catégorie | Question | recall@5 | Ce que fait la réponse |
|---|---|---|---|
| thème + date | Jazz ce week-end | 2/2 (100 %) | Cite Diomira Trio (correct) ; invente « le week-end du 26 au 28 novembre » |
| thème + date | Danse en décembre | 2/3 (67 %) | Bonnes dates ; ajoute un bal et un conte |
| public | Enfant de 6 ans | 2/5 (40 %) | Ne cite qu'un seul des 2 bons événements reçus |
| prix | Expositions gratuites | 1/5 (20 %) | La gratuité est mal captée par la recherche. La réponse cite le Marché de Noël (une brocante, pas une exposition) et oublie KHADI, qu'elle avait reçu |
| lieu | Théâtre Mandapa | 5/5 (100 %) | Recherche parfaite, mais le LLM répond « pas d'événement le 28/11 » |
| lieu + type | Conférences Hôtel de la Marine | 0/4 (0 %) | Ramène des visites au lieu des conférences car n'ont pas été trouvé par FAISS. Mistral n'a donc pas reçu les événements comportant le mot "conférence" dans le titre. |
| thème | Musique classique | 1/2 (50 %) | Cite Viva Verdi (30 mai 2027) ; le concert le plus proche (Le vol des cygnes, 2/12) n'a pas été retrouvé |
| thème | Photographie | 2/2 (100 %) | Bons événements, mais « le 2026-11-28 » et recopie de l'en-tête brut des chunks |
| détail précis | Heure des Moomins | 1/1 (100 %) | Correct : samedi 12 décembre, 15h |
| plusieurs séances | Opéranimaux | 2/2 (100 %) | « Du 19 au 29 décembre » : imprécis, il y a 3 séances (19, 22 et 29). La page de l'événement ne donne que « 19 - 29 décembre ». Les 3 dates sont dans la base, mais au chunk 5 de « Vacances culturelles », que Mistral n'a pas reçu (un seul chunk par événement) ; elles sont aussi dans les séances OpenAgenda (`timings`), que le nettoyage ne garde pas |
| événement passé | Romani Design | – | Partiel : ne recommande rien de faux, mais répond « n'est pas parmi les événements ci-dessus » (l'utilisateur ne voit pas ces événements) sans dire que l'exposition est terminée ni où elle avait lieu, car le filtre de date l'a écartée avant le LLM |
| hors périmètre | Football | – | Correct : pas de match (mais restreint à « le 2026-11-28 ») |
| hors sujet | « Bonjour » | – | Liste des événements au lieu de se présenter |

### Analyse qualitative
- **Hallucination de date : « Quels concerts de jazz à Paris ce week-end ? »** Mistral cite correctement Diomira Trio (dimanche 29/11, 18h), puis écrit que « le week-end du 26 au 28 novembre » n'est pas inclus dans Jazzycolors. Ces dates n'apparaissent dans aucun des 5 contextes reçus (vérifié dans le champ `contexts` de `results.json`) : Mistral a calculé lui-même « ce week-end » et s'est trompé (c'est le 28-29). Le juge Ragas l'a détecté : `faithfulness` = 0,25 sur cette question.
- **Bonne réponse : « À quelle heure est la séance Les Moomins attendent Noël ? »** Le chatbot répond « le samedi 12 décembre à 15h00 ». C'est exact et concis, et la source est en tête des résultats.
- **Mauvaise réponse : « Quoi au Théâtre Mandapa ? »** Les 5 événements retrouvés sont bien au Mandapa, mais le LLM répond « il n'y a pas d'événement programmé le 28/11 ». **La recherche fonctionne ; c'est la génération qui échoue.**
- **Mauvaise recherche : « Quelles conférences à l'Hôtel de la Marine ? »** Le lieu est bien compris, mais pas le type d'événement (des visites au lieu des conférences). La recherche sémantique privilégie le nom du lieu.
- **Fiabilité de Ragas :** un juge de 7B se trompe parfois. Il a mis 1,0 en `context_recall` sur les conférences, alors qu'aucune conférence attendue n'a été retrouvée (recall@5 = 0). Le recall@5 et la lecture manuelle restent donc les mesures principales.

---

## 8. Recommandations et perspectives

### Ce qui fonctionne bien
- Une chaîne complète, reproductible par scripts et testée.
- Seuls les événements à venir sont recommandés (filtre de date).
- Un événement par source, sans doublon.
- Des réponses ancrées dans les données, avec des sources citées.
- Les questions précises (un horaire, un thème) obtiennent de bons résultats.
- L'API est sécurisée et documentée (Swagger), et la démo hors ligne passe par Docker.

### Limites du POC
- **Volumétrie :** 1 717 événements, à Paris seulement. Une seule ville et un seul agenda.
- **Pages « programme » :** certaines pages regroupent plusieurs activités aux publics différents. Par exemple, « Opération Vacances culturelles » (Hôtel de la Marine) contient un jeu d'enquête « à partir de 12 ans » et le spectacle Opéranimaux « à partir de 1 an », et ses conditions d'accès (public orienté par des structures sociales, inscription avant le 10 octobre) ne sont écrites qu'au milieu du texte, sans champ dédié. À l'inverse, la page d'Opéranimaux elle-même n'indique aucun âge. Une même information est donc dispersée ou absente, ce qui gêne la recherche et le LLM, et même un humain.
- **Performance :** 37 s par réponse en local, une requête à la fois.
- **Qualité du LLM :** les dates sont mal comprises, et il oublie parfois des événements pertinents.
- **Qualité des données source :** certains festivals sont saisis comme un seul événement avec seulement quelques séances. Par exemple, Jazzycolors 2026 n'a que 2 séances (3/11 et 11/12), alors que sa description annonce un festival du 3/11 au 11/12 ; les concerts réels sont publiés comme des événements séparés. Pour une question sur une date précise, l'événement « festival » est donc ambigu.
- **Couverture thématique :** les critères structurés (gratuit, âge) sont mal captés par la recherche sémantique, et le champ `age` est souvent vide.
- **Un seul chunk par événement :** les détails en fin de longue description peuvent manquer (multi-séances). Le découpage sépare aussi des informations qui vont ensemble : pour « Vacances culturelles » (6 chunks), la date limite d'inscription est dans le chunk 1, les âges dans le chunk 2 et Opéranimaux dans le chunk 4, alors que Mistral n'a reçu que le chunk 0. Pistes : (1) chercher sur les chunks mais donner au LLM le texte complet de l'événement trouvé (environ 3 000 caractères ici, ce qui tient dans le contexte de Mistral, au prix d'un prompt plus long) ; (2) repérer au nettoyage, par des règles simples (« Date limite », « Public ciblé », « à partir de X ans »), les conditions d'accès, et les répéter dans l'en-tête de chaque chunk ; (3) les extraire avec un LLM une seule fois par nouvel événement (et non à chaque reconstruction complète).
- **Évaluation :** 13 questions, et un juge Ragas peu fiable.

### Améliorations possibles
- **Ajout d'un reranker** (cross-encoder) ou d'un classifieur d'intention (date, public, prix) avant la recherche.
- **Ajout de filtres structurés :** gratuité, âge, période. « Ce week-end » serait converti en dates par Python et écrit dans le prompt, au lieu de laisser le LLM le calculer (cause de l'hallucination observée).
- **Amélioration du prompt** (« la date sert seulement à exclure le passé ») et de la récupération : 2 chunks au maximum par événement.
- **Réponse sur les événements terminés :** aujourd'hui, le filtre de date les écarte avant le LLM, qui ne peut donc rien en dire. On pourrait, quand la question nomme un événement précis, chercher aussi parmi les événements passés et les transmettre marqués « TERMINÉ », pour répondre « cette exposition a eu lieu jusqu'au 27 novembre au Centre Tchèque ».
- **Gestion des messages hors sujet** (« Bonjour, comment ça va ? ») : si le meilleur score de similarité FAISS est trop faible, ne pas appeler le LLM et renvoyer un message d'accueil. Le seuil serait choisi en comparant les scores des questions du jeu de test et de messages hors sujet.
- **Amélioration du nettoyage :** garder les retours à la ligne, pour que les listes de séances restent lisibles ; et écrire la liste des séances (champ `timings` d'OpenAgenda) dans l'en-tête du chunk, au lieu de seulement la première et la dernière date.
- **Passage à un LLM plus puissant :** l'API Mistral (Mistral Large), qui servirait aussi de juge Ragas plus fiable.
- **Passage en production :**
  - une CI GitHub Actions (tests et build Docker) ;
  - une mise à jour planifiée de l'index ;
  - un hébergement cloud ;
  - une migration vers `langchain-faiss` (`langchain-community` est déprécié) ;
  - une interface utilisateur (Streamlit) ;
  - un jeu de test plus large.

---

## 9. Organisation du dépôt GitHub

```
puls-events-rag/
├── api/
│   └── main.py              # API FastAPI : /ask, /health, /metadata, /rebuild
├── rag/
│   └── engine.py            # moteur RAG : retrieve() + ask()
├── scripts/
│   ├── fetch_data.py        # collecte OpenAgenda -> data/raw/
│   ├── preprocess.py        # nettoyage + chunks -> data/processed/
│   └── build_index.py       # embeddings + FAISS -> faiss_index/
├── tests/
│   ├── test_fetch_data.py   # tests de la récupération (sans internet)
│   ├── test_preprocess.py   # tests unitaires du nettoyage et des données
│   ├── test_index.py        # tests unitaires de l'index
│   ├── test_engine.py       # tests de la recherche et de la génération (faux LLM)
│   └── test_evaluation.py   # tests du jeu de test et du recall@5
├── evaluation/
│   ├── test_set.json        # 13 questions annotées
│   ├── evaluate_rag.py      # recall@5 + Ragas
│   └── results.json         # résultats de l'évaluation
├── notebooks/
│   └── explore_openagenda.py  # exploration des données
├── api_test.py              # test fonctionnel de l'API lancée
├── Dockerfile, .dockerignore
├── requirements.txt
├── .env.example             # modèle des variables d'environnement
└── README.md
```

`data/` et `faiss_index/` ne sont pas versionnés : ils sont régénérés par les scripts. `.env` ne l'est pas non plus, puisqu'il contient les secrets.

---

## 10. Annexes

### Extrait du jeu de test annoté

```json
{
  "question": "À quelle heure est la séance « Les Moomins attendent Noël » ?",
  "reference": "Le samedi 12 décembre 2026 à 15h, à l'Institut finlandais (60 rue des Écoles), 5 €, dès 3 ans.",
  "expected_titles": ["Ciné famille : Les Moomins attendent Noël"],
  "category": "détail précis"
}
```

### Prompt utilisé
Voir la section 4.

### Exemple de chunk indexé (`data/processed/chunks.json`)

```
Titre : Capturer l'évolution des paysages de Paris
Dates : 5 mai - 30 novembre
Lieu : CAUE de Paris, 37/39 avenue Ledru-Rollin 75012 Paris
Format : En ligne
Statut : Programmé
Tarif / conditions : Participation en ligne ouverte à tous
Accès : 5e étage avec ascenseur
Mots-clés : photographie, photo, paysage, Paris, observatoire, Atlas, campagne, 1970
Résumé : Observatoire photo participatif des paysages parisiens
```
Métadonnées : `uid` 81513957, `last_date` 2026-11-30T23:59, `url` OpenAgenda, `chunk_index` 0.

# Puls-Events RAG – cultural events chatbot (POC)

A chatbot that recommends **upcoming cultural events in Paris**, using
Retrieval-Augmented Generation (RAG) on OpenAgenda data.

📄 **Technical report (in French): [rapport_technique.md](rapport_technique.md)**:
architecture, technical choices, models, evaluation results and improvements.

- **Data**: OpenAgenda API, Paris, events from the last 12 months
  (1,717 events, 3,256 chunks).
- **Search**: FAISS vector index, `intfloat/multilingual-e5-small` embeddings,
  filter on upcoming events only, one chunk per event, top 5.
- **Generation**: Mistral 7B, run locally with Ollama.
- **API**: FastAPI, with `/ask`, `/health`, `/metadata` and a protected `/rebuild`.

## Architecture

```
OpenAgenda API
   │  scripts/fetch_data.py   -> data/raw/events.json
   │  scripts/preprocess.py   -> data/processed/events_clean.json + chunks.json
   │  scripts/build_index.py  -> faiss_index/
   ▼
rag/engine.py   retrieve(): FAISS search + date filter + one chunk per event
                ask():      prompt + Mistral (Ollama) -> answer + sources
   ▼
api/main.py     POST /ask   GET /health   GET /metadata   POST /rebuild (X-API-Key)
```

## Project structure

| Path | Role |
|---|---|
| `scripts/` | Data pipeline: fetch, clean and chunk, build the index |
| `rag/engine.py` | RAG logic (separate from the API) |
| `api/main.py` | REST API |
| `tests/` | Unit tests (pytest) |
| `api_test.py` | Functional test of the running API |
| `evaluation/` | Annotated test set + evaluation script |
| `notebooks/` | Data exploration |

## Installation

Requirements: Python 3.12 and [Ollama](https://ollama.com).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull mistral
cp .env.example .env        # then fill in your keys
```

## Build the data and the index

```bash
python scripts/fetch_data.py      # needs OPENAGENDA_API_KEY
python scripts/preprocess.py
python scripts/build_index.py
```

## Run the API

```bash
uvicorn api.main:app
```

Swagger documentation: http://127.0.0.1:8000/docs

```bash
curl -X POST http://127.0.0.1:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "Quels concerts de jazz à Paris ce week-end ?"}'
```

`GET /metadata` describes the data behind the answers (number of chunks, date
the index was built, city, models):

```bash
curl http://127.0.0.1:8000/metadata
```

`POST /rebuild` downloads the data again and rebuilds the index. It needs the
header `X-API-Key: <REBUILD_API_KEY>`. Without a valid key it returns 401.

## Tests

```bash
pytest                       # unit tests
python api_test.py           # functional test (the API must be running)
```

## Evaluation

The test set has 13 annotated questions in `evaluation/test_set.json`, by
category: theme, date, audience, price, place, precise detail, past event,
out of scope and off topic. The date is frozen at **2026-11-28**, the day the
answers were annotated.

```bash
python -m evaluation.evaluate_rag           # recall@5 of the search + answers
python -m evaluation.evaluate_rag --ragas   # + Ragas scores (Mistral as judge, slow)
```

The results are saved in `evaluation/results.json`. Ragas is not in
`requirements.txt` because it is only needed for the evaluation:
`pip install ragas==0.4.4 openai`.

## Docker

The image contains the code, the FAISS index and the embedding model, so it
runs **without internet**. Ollama stays on the host machine.

```bash
docker build -t puls-events-rag .
docker run -p 8000:8000 --env-file .env puls-events-rag
```

## Security

- Keys are only in `.env`, which is not versioned (see `.env.example`).
- `/rebuild` is protected by an API key, compared with `secrets.compare_digest`.
- Questions are validated: 1 to 500 characters, and not only spaces.

## Known limits

- Mistral 7B is weak at reasoning on dates ("this weekend").
- Only one chunk per event is sent to the LLM, so details at the end of long
  descriptions can be missed.
- The `age` field is empty for most events.
- `langchain-community` FAISS is deprecated (migration to `langchain-faiss` planned).

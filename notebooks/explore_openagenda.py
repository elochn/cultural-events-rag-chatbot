"""Exploration notebook of the Puls-Events RAG project (draft, run cell by cell).

The clean, reusable code lives in scripts/, rag/ and api/. This notebook keeps
the experiments that led to each choice, in the order of the pipeline:

    1. OpenAgenda API        -> how to fetch the events
    2. Raw data              -> which fields exist, how often they are filled
    3. Cleaning              -> one clean row per event (scripts/preprocess.py)
    4. Chunking              -> header + pieces of description (scripts/preprocess.py)
    5. Embeddings            -> text -> vector (e5-small)
    6. FAISS index           -> store and search the vectors (scripts/build_index.py)
    7. LLM                   -> Ollama (local) and the Mistral API test
    8. Retrieval             -> date filter + one chunk per event (rag/engine.py)
    9. Test set annotation   -> find the ground truth (evaluation/test_set.json)
    Appendix                 -> first draft of fetch_events (course example)

Run it from the notebooks/ folder: paths start with "../".
"""

# %% 0. Setup: imports and API key (run this cell first)
import json
import os
import re
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

sys.path.append("..")                     # so the notebook can import scripts/ and rag/

load_dotenv()
api_key = os.getenv("OPENAGENDA_API_KEY")
BASE_URL = "https://api.openagenda.com/v2"
AGENDA_UID = 56500817                     # "OpenAgenda en Ile-de-France" (chosen in 1.7)

print("API key loaded:", api_key is not None)
print("Current folder:", Path.cwd())      # must end with notebooks/ for the "../" paths


# %%
# =============================================================================
# 1. OpenAgenda API: how to fetch the events
# =============================================================================

# %% 1.1 First call: search agendas, look at the raw response
resp = requests.get(
    f"{BASE_URL}/agendas",
    params={"key": api_key, "search": "Paris", "size": 5},
)
data = resp.json()

print("HTTP status   :", resp.status_code)
print("Type          :", type(data))
print("Top-level keys:", list(data.keys()))

# %% 1.2 List the agendas found
agendas = data.get("agendas", [])
print("Number of agendas returned:", len(agendas))
print()
for agenda in agendas:
    print(agenda.get("uid"), "|", agenda.get("title"))

# %% 1.3 Find the official agendas for each candidate
CANDIDATES = ["Ville de Paris", "Seine-Saint-Denis", "Ile-de-France"]

for ville in CANDIDATES:
    resp = requests.get(
        f"{BASE_URL}/agendas",                           # search AGENDAS
        headers={"key": api_key},
        params={"size": 10, "official": 1, "search": ville},
    )
    data = resp.json()

    print(f"=== {ville} (status {resp.status_code}) ===")
    for agenda in data.get("agendas", []):
        print(f"   {agenda.get('uid')} | {agenda.get('title')}")
    print()

# %% 1.4 Compare the volume of candidate agendas
CANDIDATES = {
    "OpenAgenda en IDF": 56500817,
    "Theatre de la Ville": 52278336,
    "DRAC IDF musique": 73237661,
    "MAAD 93": 54046098,
}

for name, uid in CANDIDATES.items():
    resp = requests.get(
        f"{BASE_URL}/agendas/{uid}/events",
        headers={"key": api_key},
        params={"size": 1},
    )
    data = resp.json()
    print(f"{name:22} | status {resp.status_code} | total events: {data.get('total')}")

# %% 1.5 Fetch ONE event from the chosen agenda and inspect it
one_year_ago = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")

resp = requests.get(
    f"{BASE_URL}/agendas/{AGENDA_UID}/events",
    params={"key": api_key, "size": 3, "timings[gte]": one_year_ago, "city[]": "Paris"},
)
data = resp.json()

print("HTTP status   :", resp.status_code)
print("Top-level keys:", list(data.keys()))
print("Total events in this agenda:", data.get("total"))
print("Pagination    :", data.get("after"), "| sort:", data.get("sort"))
print()

event = data["events"][0]
print("Fields of one event:", list(event.keys()))
print()
print(json.dumps(event, indent=2, ensure_ascii=False)[:2000])

# %% 1.6 Fetch one page of events into a DataFrame
resp = requests.get(
    f"{BASE_URL}/agendas/{AGENDA_UID}/events",
    params={"key": api_key, "size": 20},
)
data = resp.json()

df = pd.DataFrame(data.get("events", []))
print("Shape (rows, columns):", df.shape)
print("Columns:", list(df.columns))
print("Pagination token 'after':", data.get("after"))
df.head()

# %% 1.7 Check filters: does the total change?
tests = {
    "no filter":          {},
    "last year + future": {"timings[gte]": one_year_ago},
    "city = Paris":       {"city[]": "Paris"},
    "both":               {"timings[gte]": one_year_ago, "city[]": "Paris"},
}

for label, filters in tests.items():
    resp = requests.get(
        f"{BASE_URL}/agendas/{AGENDA_UID}/events",
        headers={"key": api_key},
        params={"size": 1, **filters},
    )
    print(f"{label:20} | status {resp.status_code} | total: {resp.json().get('total')}")

# %% 1.8 Pagination with filters: collect all the events
FILTERS = {"city[]": "Paris", "timings[gte]": one_year_ago}   # Paris + since one year

all_events = []
after = None
for page in range(1, 30):
    params = {"size": 100, **FILTERS}
    if after:
        params["after[]"] = after
    data = requests.get(
        f"{BASE_URL}/agendas/{AGENDA_UID}/events",
        headers={"key": api_key},
        params=params,
    ).json()

    events = data.get("events", [])
    print(f"Page {page}: {len(events)} events")
    if not events:
        break
    all_events.extend(events)

    after = data.get("after")
    if not after:
        break

uids = [event["uid"] for event in all_events]
print("\nCollected:", len(all_events), "| unique:", len(set(uids)))

# %% 1.9 Show events in a human-friendly way
def show_event(event):
    location = event.get("location") or {}
    print("TITLE      :", (event.get("title") or {}).get("fr"))
    print("DESCRIPTION:", (event.get("description") or {}).get("fr"))
    print("DATES      :", (event.get("dateRange") or {}).get("fr"))
    print("PLACE      :", location.get("name"), "|", location.get("address"))
    print("KEYWORDS   :", (event.get("keywords") or {}).get("fr"))
    print("MODE       :", event.get("attendanceMode"))
    print("SOURCE     :", (event.get("originAgenda") or {}).get("title"))
    print("-" * 70)

for event in all_events[:5]:
    show_event(event)

# %% 1.10 Does 'detailed=1' give more text?
for detailed in [0, 1]:
    data = requests.get(
        f"{BASE_URL}/agendas/{AGENDA_UID}/events",
        headers={"key": api_key},
        params={"size": 1, **FILTERS, "detailed": detailed},
    ).json()
    event = data["events"][0]
    long_desc = (event.get("longDescription") or {}).get("fr") or ""
    print(f"detailed={detailed} | {len(event)} fields | longDescription: {len(long_desc)} characters")

# %% 1.11 What does a longDescription look like?
print(long_desc[:1500])

# %% 1.12 Data quality overview
total = len(all_events)
no_description = sum(1 for e in all_events if not (e.get("description") or {}).get("fr"))
modes = Counter(e.get("attendanceMode") for e in all_events)

print("Total events          :", total)
print("Without description   :", no_description)
print("attendanceMode values :", dict(modes))

# %% 1.13 Events without a French description, but with another language
other_lang_only = []                               # empty list to fill

for event in all_events:                           # look at each event, one by one
    description = event.get("description") or {}   # the description dict, or {} if missing
    has_french = bool(description.get("fr"))       # is there a non-empty "fr" text?
    has_other = len(description) > 0               # is there at least one language?

    if not has_french and has_other:               # no French, but something else
        other_lang_only.append(event)              # keep this event aside

print("Events without FR but with another language:", len(other_lang_only))

for event in other_lang_only[:3]:                  # show the first 3
    description = event["description"]
    print("Languages:", list(description.keys()))
    print("Text     :", list(description.values())[0][:150])
    print("-" * 60)


# %%
# --------------- 1.b Understanding 'after' (cursor pagination) ---------------

# %% 1.14 Cursor pagination on agendas: page 1, then page 2
params = {"size": 2, "official": 1}

data1 = requests.get(f"{BASE_URL}/agendas", headers={"key": api_key}, params=params).json()
print("Page 1:", [a["uid"] for a in data1["agendas"]], "| after =", data1["after"])

data2 = requests.get(f"{BASE_URL}/agendas", headers={"key": api_key},
                     params={**params, "after[]": data1["after"]}).json()
print("Page 2:", [a["uid"] for a in data2["agendas"]], "| after =", data2["after"])

# %% 1.15 First page of events: look at the bookmark we receive
params = {"size": 3, **FILTERS}          # only 3 events, to keep it readable
data = requests.get(f"{BASE_URL}/agendas/{AGENDA_UID}/events",
                    headers={"key": api_key}, params=params).json()

for event in data["events"]:
    print("Page 1 ->", event["uid"], (event.get("title") or {}).get("fr"))
bookmark = data.get("after")
print("Bookmark received (after):", bookmark)

# %% 1.16 Second page: give the bookmark back
params = {"size": 3, **FILTERS, "after[]": bookmark}
data = requests.get(f"{BASE_URL}/agendas/{AGENDA_UID}/events",
                    headers={"key": api_key}, params=params).json()

for event in data["events"]:
    print("Page 2 ->", event["uid"], (event.get("title") or {}).get("fr"))
print("\nNew bookmark:", data.get("after"))

# %% 1.17 What if we forget the bookmark? (we get page 1 again)
params = {"size": 3, **FILTERS}          # no "after[]"
data = requests.get(f"{BASE_URL}/agendas/{AGENDA_UID}/events",
                    headers={"key": api_key}, params=params).json()

for event in data["events"]:
    print("No bookmark ->", event["uid"], (event.get("title") or {}).get("fr"))

# %% 1.18 What is inside the response envelope (everything except the events)?
for key in data.keys():
    if key == "events":
        print(f"{key:10} | {type(data[key]).__name__:6} | {len(data[key])} events (skipped)")
    else:
        print(f"{key:10} | {type(data[key]).__name__:6} | {data[key]}")

# %% 1.19 What does .get(key, default) do?
fake_error_response = {"success": False, "message": "forbidden"}
print(fake_error_response.get("events", []))   # -> []  (no crash)
print(fake_error_response.get("events"))       # -> None
# print(fake_error_response["events"])         # -> KeyError (uncomment to see)


# %%
# =============================================================================
# 2. Raw data: which fields, how often filled
# =============================================================================
# From here on, no more API calls: we read data/raw/events.json (written by scripts/fetch_data.py).

# %% 2.1 Load the raw file and look at the candidate fields of one event
with open(Path("../data/raw/events.json"), encoding="utf-8") as f:
    raw_events = json.load(f)

print("Events loaded:", len(raw_events))
print("'longDescription' in first event:", "longDescription" in raw_events[0])

event = raw_events[0]
candidates = ["uid", "title", "description", "longDescription", "keywords",
              "dateRange", "firstTiming", "lastTiming", "location",
              "attendanceMode", "canonicalUrl", "status"]

for field in candidates:
    value = event.get(field)
    print(f"\n=== {field} ({type(value).__name__}) ===")
    print(str(value)[:300])                   # only the first 300 characters

# %% 2.2 All fields of the raw file: how often filled + one example
all_keys = set()
for event in raw_events:
    for key in event.keys():
        all_keys.add(key)                     # collect every field name seen

for key in sorted(all_keys):
    filled = 0
    example = None
    for event in raw_events:
        value = event.get(key)
        if value not in (None, "", [], {}):   # "filled" = not empty
            filled += 1
            if example is None:
                example = value
    print(f"{key:20} {filled:5}/{len(raw_events)}  {str(example)[:70]}")


# %%
# =============================================================================
# 3. Cleaning: one clean row per event (-> scripts/preprocess.py)
# =============================================================================

# %% 3.1 Get text: French first, otherwise any available language
def get_text(multilang):
    """Return the 'fr' text, else the first non-empty text, else ''."""
    if not multilang:
        return ""
    if multilang.get("fr"):
        return multilang["fr"]
    for value in multilang.values():
        if value:
            return value
    return ""

print(get_text({"fr": "Bonjour"}))                        # -> Bonjour
print(get_text({"en": "Texte rangé en en"}))              # -> Texte rangé en en
print(repr(get_text(None)))                               # -> ''
print(get_text({"fr": "", "de": "Hallo", "es": "Holà"}))  # -> Hallo

# %% 3.2 Is there Markdown in longDescription?
text = get_text(raw_events[0].get("longDescription"))
print(repr(text[:400]))     # repr shows the raw string, symbols included

# %% 3.3 Clean Markdown
def clean_markdown(text):
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # [text](url) -> text
    text = re.sub(r"https?://\S+", "", text)               # bare URLs -> removed
    text = re.sub(r"[#*_>`]", "", text)                    # Markdown symbols
    text = re.sub(r"\s+", " ", text)                       # many spaces/lines -> one space
    return text.strip()

sample = "### Infos\n**Gratuit** ! Réservez [ici](https://exemple.fr) ou https://x.fr"
print("Text with Markdown to be removed: \n", sample)
print("\nCleaned text: \n", clean_markdown(sample))

# %% 3.4 Flatten one raw event into one clean row
def flatten_event(event):
    location = event.get("location") or {}
    keywords = (event.get("keywords") or {}).get("fr") or []
    return {
        "uid": event.get("uid"),
        "title": get_text(event.get("title")),
        "description": get_text(event.get("description")),
        "long_description": clean_markdown(get_text(event.get("longDescription"))),
        "keywords": ", ".join(keywords),
        "date_range": get_text(event.get("dateRange")),
        "first_date": (event.get("firstTiming") or {}).get("begin"),
        "last_date": (event.get("lastTiming") or {}).get("end"),
        "location_name": location.get("name"),
        "address": location.get("address"),
        "city": location.get("city"),
        "url": event.get("canonicalUrl"),
    }

print("Event to flatten:", str(raw_events[0])[:500])
row = flatten_event(raw_events[0])
for key, value in row.items():
    print(f"{key:17}: {str(value)[:80]}")

# %% 3.5 Clean all events, check quality, save
rows = []
for event in raw_events:
    rows.append(flatten_event(event))
df = pd.DataFrame(rows)

print("Rows              :", len(df))
print("Duplicate uids    :", df["uid"].duplicated().sum())
print("Empty title       :", (df["title"] == "").sum())
print("Empty long desc   :", (df["long_description"] == "").sum())
print("Cities            :", df["city"].value_counts().head(5).to_dict())

output = Path("../data/processed/events_clean_notebook.json")
output.parent.mkdir(parents=True, exist_ok=True)
df.to_json(output, orient="records", force_ascii=False, indent=2)
print("Saved to", output.resolve())


# %%
# =============================================================================
# 4. Chunking: header + pieces of description (-> scripts/preprocess.py)
# =============================================================================

# %% 4.1 Build one text per event (what the chatbot will search in)
def build_text(row):
    parts = [
        f"Titre : {row['title']}",
        f"Dates : {row['date_range']}",
        f"Lieu : {row['location_name']}, {row['address']}",
        f"Mots-clés : {row['keywords']}",
        f"Résumé : {row['description']}",
        f"Description : {row['long_description']}",
    ]
    return "\n".join(parts)

df["text"] = df.apply(build_text, axis=1)
print(df["text"].iloc[0][:500])

# %% 4.2 How long are the texts? (to choose a chunk size)
lengths = df["text"].str.len()
print(lengths.describe().round())
print("Texts longer than 1000 chars:", (lengths > 1000).sum())

# %% 4.3 Split long texts into chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

long_text = df.loc[lengths.idxmax(), "text"]      # the longest event
chunks = splitter.split_text(long_text)
print("Number of chunks:", len(chunks))
print("\n--- Chunk 2 ---\n", chunks[1][:300])

# %% 4.4 Split only the description, then put the header back on every chunk
def build_header(row):
    return (f"Titre : {row['title']}\n"
            f"Dates : {row['date_range']}\n"
            f"Lieu : {row['location_name']}, {row['address']}\n"
            f"Mots-clés : {row['keywords']}")

def build_chunks(row):
    header = build_header(row)
    body = f"Résumé : {row['description']}\nDescription : {row['long_description']}"
    pieces = splitter.split_text(body)       # split ONLY the body
    chunks = []
    for piece in pieces:
        chunks.append(header + "\n" + piece) # glue the header in front of each piece
    return chunks

row = df.loc[lengths.idxmax()]               # the same longest event as in 4.3
print(build_header(row))
chunks = build_chunks(row)
print("Number of chunks:", len(chunks))
print("\n--- Chunk 2 ---\n", chunks[1][:400])

# %% 4.5 Overlap demo
text = "Concert de jazz au Sunset. Entrée gratuite pour les moins de 26 ans, sur réservation."
for overlap in [0, 20]:
    demo = RecursiveCharacterTextSplitter(chunk_size=40, chunk_overlap=overlap)
    print(f"overlap={overlap}:", demo.split_text(text))

# %% 4.6 Chunk statistics (on the real chunks.json written by scripts/preprocess.py)
with open("../data/processed/chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)

meta = pd.DataFrame([c["metadata"] for c in chunks])   # one row per chunk, one column per metadata
counts = meta["uid"].value_counts()                     # uid -> how many chunks
print("Chunks              :", len(meta))
print("Events              :", counts.size)
print("Events with 1 chunk :", (counts == 1).sum())
print("Max chunks per event:", counts.max())


# %%
# =============================================================================
# 5. Embeddings: text -> vector (intfloat/multilingual-e5-small)
# =============================================================================

# %% 5.1 See embeddings: similar meanings -> high score
from langchain_huggingface import HuggingFaceEmbeddings

emb = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-small",
                            encode_kwargs={"normalize_embeddings": True})
sentences = ["concert de jazz", "soirée de musique improvisée", "atelier de poterie"]
vectors = emb.embed_documents(sentences)          # 3 texts -> 3 vectors
print("Vector size:", len(vectors[0]))            # each vector = 384 numbers
print("First 5 numbers:", [round(x, 3) for x in vectors[0][:5]])
for i in range(1, 3):
    similarity = sum(a * b for a, b in zip(vectors[0], vectors[i]))   # dot product
    print(f"'{sentences[0]}' vs '{sentences[i]}': {similarity:.2f}")

# %% 5.2 Inside the model (model card code, with French examples)
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

def average_pool(last_hidden_states, attention_mask):
    # one vector per token -> average them -> one vector per text (ignore padding)
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]

input_texts = [
    "query: concert de jazz",                               # the question
    "passage: Soirée de musique improvisée au Sunset.",     # a text to search in
    "passage: Atelier de poterie pour enfants.",            # another text
]
tokenizer = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")
model = AutoModel.from_pretrained("intfloat/multilingual-e5-small")

batch = tokenizer(input_texts, max_length=512, padding=True, truncation=True, return_tensors="pt")
print("Tokens of text 0:", tokenizer.convert_ids_to_tokens(batch["input_ids"][0]))

outputs = model(**batch)
vecs = F.normalize(average_pool(outputs.last_hidden_state, batch["attention_mask"]), p=2, dim=1)
print("Shape:", tuple(vecs.shape))                          # (3 texts, 384 numbers)
print("Question vs passages:", ((vecs[:1] @ vecs[1:].T) * 100).tolist())

# %% 5.3 Same thing in 3 lines with sentence-transformers
from sentence_transformers import SentenceTransformer

st_model = SentenceTransformer("intfloat/multilingual-e5-small")
st_vecs = st_model.encode(input_texts, normalize_embeddings=True)
print("Shape:", st_vecs.shape)
print("Question vs passages:", (st_vecs[:1] @ st_vecs[1:].T * 100).round(1))

# %% 5.4 Embedding model, with the e5 prefixes (same as build_index.py)
embeddings = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-small",
    encode_kwargs={"normalize_embeddings": True, "prompt": "passage: "},
    query_encode_kwargs={"normalize_embeddings": True, "prompt": "query: "},
)
print("Vector size:", len(embeddings.embed_query("concert de jazz")))


# %%
# =============================================================================
# 6. FAISS index: store and search the vectors (-> scripts/build_index.py)
# =============================================================================

# %% 6.1 Load our chunks and turn 100 of them into LangChain Documents
from langchain_core.documents import Document

with open("../data/processed/chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)

documents = [Document(page_content=c["text"], metadata=c["metadata"]) for c in chunks[:100]]
print(len(documents), "documents")
print(documents[0].page_content[:200])
print(documents[0].metadata)

# %% 6.2 Tiny demo: FAISS on 3 sentences (demo_ names: do not overwrite ours)
from langchain_community.vectorstores import FAISS

demo_docs = [
    Document(page_content="Concert de jazz au Sunset", metadata={"source": "demo1"}),
    Document(page_content="Atelier de poterie pour enfants", metadata={"source": "demo2"}),
    Document(page_content="Hello, world!", metadata={"source": "demo3"}),
]
demo_store = FAISS.from_documents(demo_docs, embeddings)
for doc, score in demo_store.similarity_search_with_score("soirée musicale", k=3):
    print(f"{score:.3f} | {doc.page_content}")      # L2 distance: lower = closer

# %% 6.3 Build a test index on our 100 documents and save it
vectorstore = FAISS.from_documents(documents, embeddings)
vectorstore.save_local("../faiss_index_test")
print("Vectors in index:", vectorstore.index.ntotal)
print("Index type:", type(vectorstore.index).__name__)

# %% 6.4 Reload the saved index (no recomputation)
vectorstore = FAISS.load_local("../faiss_index_test", embeddings,
                               allow_dangerous_deserialization=True)
print("Reloaded vectors:", vectorstore.index.ntotal)

# %% 6.5 Search: the 3 closest chunks to a question
results = vectorstore.similarity_search_with_score("concert de jazz", k=3)
for doc, score in results:
    print(f"{score:.3f} | {doc.metadata['title']}")

# %% 6.6 Open the real index (faiss_index/) and look inside
import numpy as np
from scripts.build_index import load_index

vs = load_index()                        # reads index.faiss + index.pkl

# index.faiss: the vectors
print(vs.index.ntotal, vs.index.d)       # how many vectors, size of each
print(vs.index.reconstruct(0)[:5])       # first 5 numbers of vector n°0

# index.pkl: position -> id -> Document
first_id = vs.index_to_docstore_id[0]
doc = vs.docstore.search(first_id)
print(first_id)
print(doc.page_content[:200])
print(doc.metadata)

# %% 6.7 Search by hand: exactly what similarity_search does for us
q = vs.embeddings.embed_query("concert de jazz")                            # 1. question -> vector
distances, positions = vs.index.search(np.array([q], dtype="float32"), 3)  # 2. FAISS: 3 closest positions
print(distances, positions)
for p in positions[0]:
    doc = vs.docstore.search(vs.index_to_docstore_id[p])                   # 3. position -> id -> Document
    print(doc.metadata["title"])

# %% 6.8 The same thing, with LangChain, in one line
for doc, score in vs.similarity_search_with_score("concert de jazz", k=3):
    print(f"{score:.3f} | {doc.metadata['title']}")


# %%
# =============================================================================
# 7. LLM: Ollama (local, chosen) and the Mistral API test
# =============================================================================

# %% 7.1 Ollama: local Mistral 7B through LangChain (needs "ollama serve" running)
from langchain_ollama import ChatOllama

llm = ChatOllama(model="mistral", temperature=0.9)
response = llm.invoke("Dis bonjour en une phrase.")
print(response.content)

# %% 7.2 Mistral API test (fails with 402: the free mode has no API access)
from mistralai.client import Mistral

load_dotenv(override=True)                 # reload .env (the file changed)
client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))

response = client.chat.complete(
    model="mistral-small-2603",
    messages=[{"role": "user", "content": "Dis bonjour en une phrase."}],
)
print(response.choices[0].message.content)


# %%
# =============================================================================
# 8. Retrieval: date filter + one chunk per event (-> rag/engine.py)
# =============================================================================

# %% 8.1 Compare the 3 retrieval versions
vectorstore = load_index()
today = date.today().isoformat()
question = "Je cherche un concert de jazz."

print("== V1: 5 closest chunks")
for doc in vectorstore.similarity_search(question, k=5):
    print(" ", doc.metadata["last_date"][:10], doc.metadata["title"])

print("== V2: + only events not finished")
for doc in vectorstore.similarity_search(question, k=5, fetch_k=50,
                                         filter=lambda m: m["last_date"][:10] >= today):
    print(" ", doc.metadata["last_date"][:10], doc.metadata["title"])

print("== V3: + one chunk per event (what rag/engine.py does)")
from rag.engine import retrieve
for doc in retrieve(question):
    print(" ", doc.metadata["last_date"][:10], doc.metadata["title"])

# We will keep the V3

# %%
# =============================================================================
# 9. Test set annotation: find the ground truth (-> evaluation/test_set.json)
# =============================================================================
# Method: 1. write the rule  2. search wide  3. read the text  4. drop false positives  5. keep the best.

# %% 9.1 Search candidates for one question (overview + passages around the keyword)
EVAL_DATE = "2026-11-28"                                          # frozen evaluation date

df = pd.read_json("../data/processed/events_clean.json")
upcoming = df[df["last_date"].astype(str).str[:10] >= EVAL_DATE]  # same filter as engine.py

keyword = "enfant"                                                # change it for each question
mask = (upcoming["title"].str.contains(keyword, case=False)
        | upcoming["long_description"].str.contains(keyword, case=False))
results = upcoming[mask]
print(len(results), "events found")

# Overview: one line per event
with pd.option_context("display.max_colwidth", None):
    display(results[["title", "first_date", "last_date", "location_name", "conditions"]])

# Details: one card per event, to judge if it really answers the question
for _, event in results.iterrows():
    print("=" * 80)
    print(event["title"])
    print(f"Dates : {event['first_date'][:16]} -> {event['last_date'][:16]}")
    print(f"Lieu  : {event['location_name']}")
    print(f"Âge   : {event['age'] or '-'} | Conditions : {event['conditions'] or '-'}")
    print(f"Résumé: {event['description']}")

    text = event["long_description"]
    for match in re.finditer(keyword, text, flags=re.IGNORECASE):   # every place the keyword appears
        start = max(0, match.start() - 150)                         # 150 characters before (not below 0)
        print(f"  ...{text[start:match.end() + 150]}...")           # and 150 after

# %% 9.2 Read one event in full, with line breaks (to understand its structure)
title_part = "Vacances culturelles"                     # part of the title to read
event = df[df["title"].str.contains(title_part, regex=False)].iloc[0]
print(event["title"], "|", event["url"])

text = event["long_description"]
text = re.sub(r"\s*-{5,}\s*", "\n\n", text)             # "-----" = start of a new activity
text = text.replace(" • ", "\n  • ")                     # one session per line
text = re.sub(r" (Public ciblé|Dates et horaires|Nombre de places|Durée)", r"\n\1", text)
print(text)

# %% 9.3 Print titles in JSON format (ready to paste into test_set.json)
for title in results["title"]:                          # results = the search in 9.1
    print(json.dumps(title, ensure_ascii=False))

# %% 9.4 Check that every expected title exists in the data
with open("../evaluation/test_set.json", encoding="utf-8") as f:
    test_set = json.load(f)

all_titles = set(df["title"])
for item in test_set:
    for title in item["expected_titles"]:
        if title not in all_titles:
            print("NOT FOUND:", repr(title), "in", item["question"])
print(len(test_set), "questions checked")


# %%
# =============================================================================
# Appendix: first draft of fetch_events (course example, replaced by scripts/fetch_data.py)
# =============================================================================

# %% A.1 Draft fetch_events (any city, one year back)
def fetch_events(city: str, api_key: str) -> pd.DataFrame:
    base_url = "https://api.openagenda.com/v2/events"
    one_year_ago = (datetime.now() - timedelta(days=365)).isoformat()
    all_events, after = [], None
    while True:
        params = {
            "key": api_key,
            "size": 100,
            "city[]": city,
            "after[timings.end]": one_year_ago,
            **({"after": after} if after else {}),
        }
        resp = requests.get(base_url, params=params)
        data = resp.json()
        events = data.get("events", [])
        if not events:
            break
        all_events.extend(events)
        after = data.get("after")      # pagination token
    return pd.DataFrame(all_events)

print(fetch_events("Toulouse", api_key))


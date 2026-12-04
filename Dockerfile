# Puls-Events RAG API in a container.
# Internet is needed only at BUILD time (Python packages + embedding model).
# At RUN time the API works offline: index and model are inside the image,
# and the LLM runs in Ollama on the host machine.
FROM python:3.12-slim

WORKDIR /app

# 1. Dependencies first (cached layer). CPU-only torch keeps the image smaller.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cpu

# 2. Download the embedding model now, so the container never needs internet for it
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('intfloat/multilingual-e5-small')"
ENV HF_HUB_OFFLINE=1

# 3. Code + ready-made FAISS index (built beforehand with scripts/build_index.py)
COPY rag/ rag/
COPY api/ api/
COPY scripts/ scripts/
COPY faiss_index/ faiss_index/

# 4. Ollama runs on the host, not in the container
ENV OLLAMA_HOST=http://host.docker.internal:11434

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

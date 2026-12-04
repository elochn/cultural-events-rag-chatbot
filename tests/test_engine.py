"""Tests for the search and the generation (rag/engine.py). Run: python -m pytest -v

The real FAISS index is used for the search. Mistral is replaced by a fake LLM,
so the tests are fast and do not need Ollama.
"""
import pytest

from scripts.build_index import INDEX_DIR

if not INDEX_DIR.exists():
    pytest.skip("Run scripts/build_index.py first", allow_module_level=True)

from rag import engine   # loads the index once

TODAY = "2026-11-28"     # same frozen date as the evaluation


class FakeAnswer:
    content = "Voici un concert de jazz."


class FakeLLM:
    """Replaces Mistral: remembers the prompt and returns a fixed answer."""
    def invoke(self, prompt):
        self.prompt = prompt
        return FakeAnswer()


def test_retrieve_returns_upcoming_and_different_events():
    docs = engine.retrieve("concert de jazz", today=TODAY)
    assert len(docs) == engine.TOP_K                         # still right if TOP_K changes
    uids = [doc.metadata["uid"] for doc in docs]
    assert len(uids) == len(set(uids))                      # 5 different events
    for doc in docs:
        assert doc.metadata["last_date"][:10] >= TODAY      # none is finished


def test_ask_builds_prompt_and_returns_answer_with_sources(monkeypatch):
    fake_llm = FakeLLM()
    monkeypatch.setattr(engine, "llm", fake_llm)

    result = engine.ask("concert de jazz", today=TODAY)

    # what the LLM received
    assert "concert de jazz" in fake_llm.prompt             # the question
    assert TODAY in fake_llm.prompt                         # today's date
    assert result["contexts"][0] in fake_llm.prompt         # the retrieved events
    # what the API sends back
    assert result["answer"] == "Voici un concert de jazz."
    assert len(result["sources"]) == engine.TOP_K
    for source in result["sources"]:
        assert source["title"] and source["url"]

"""Tests for the evaluation (evaluation/). Run: python -m pytest -v

1. The annotated test set is valid.
2. recall@5 is computed correctly (Mistral is replaced by a fake answer).
"""
import json

import pytest

from scripts.build_index import INDEX_DIR
from scripts.preprocess import CLEAN_PATH

TEST_SET_PATH = "evaluation/test_set.json"


@pytest.fixture
def test_set():
    with open(TEST_SET_PATH, encoding="utf-8") as f:
        return json.load(f)


def test_every_question_is_annotated(test_set):
    for item in test_set:
        assert item["question"] and item["reference"] and item["category"]
        assert isinstance(item["expected_titles"], list)


def test_expected_titles_exist_in_the_data(test_set):
    if not CLEAN_PATH.exists():
        pytest.skip("Run scripts/preprocess.py first")
    with open(CLEAN_PATH, encoding="utf-8") as f:
        titles = set(event["title"] for event in json.load(f))
    for item in test_set:
        for title in item["expected_titles"]:
            assert title in titles, f"unknown title: {title}"


def test_recall_at_5(monkeypatch):
    if not INDEX_DIR.exists():
        pytest.skip("Run scripts/build_index.py first")
    from evaluation import evaluate_rag

    def fake_ask(question, today):   # the chatbot "retrieves" A, X, Y, Z, W
        titles = ["A", "X", "Y", "Z", "W"]
        return {"answer": "...", "contexts": [],
                "sources": [{"title": t, "url": ""} for t in titles]}

    monkeypatch.setattr(evaluate_rag, "ask", fake_ask)
    items = [
        {"question": "q1", "reference": "", "category": "", "expected_titles": ["A", "B"]},
        {"question": "q2", "reference": "", "category": "",
         "expected_titles": ["A", "B", "C", "D", "E", "F", "G"]},
        {"question": "q3", "reference": "", "category": "", "expected_titles": []},
    ]
    results = evaluate_rag.run_chatbot(items)

    assert results[0]["recall_at_5"] == 0.5      # 1 found out of 2
    assert results[1]["recall_at_5"] == 0.2      # 1 found out of 5 (7 expected, max 5)
    assert results[2]["recall_at_5"] is None     # nothing expected: no score

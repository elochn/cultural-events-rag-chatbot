"""Evaluate the RAG chatbot on the annotated test set.

Step 1 (always): ask the 13 questions, measure the retrieval, save the answers.
Step 2 (option --ragas): score the answers with Ragas, Mistral (Ollama) as judge.

Run from the project root (Ollama must be running):
    python -m evaluation.evaluate_rag            # step 1 only (~10 min)
    python -m evaluation.evaluate_rag --ragas    # step 1 + Ragas (much longer)
"""
import json
import sys
import time
from pathlib import Path

from rag.engine import ask

EVAL_DATE = "2026-11-28"   # frozen date: the test set was annotated for this day
TEST_SET = Path("evaluation/test_set.json")
RESULTS = Path("evaluation/results.json")


def run_chatbot(test_set):
    """Ask every question and compare the 5 retrieved events with the expected ones."""
    results = []
    for i, item in enumerate(test_set, 1):
        start = time.time()
        output = ask(item["question"], today=EVAL_DATE)
        retrieved = [source["title"] for source in output["sources"]]
        found = [title for title in item["expected_titles"] if title in retrieved]
        expected = item["expected_titles"]
        # recall@5: share of the expected events found among the 5 retrieved
        # (an event list longer than 5 cannot be fully found: we divide by 5 at most)
        recall = len(found) / min(len(expected), 5) if expected else None
        results.append({**item,
                        "answer": output["answer"],
                        "retrieved_titles": retrieved,
                        "contexts": output["contexts"],
                        "found_titles": found,
                        "recall_at_5": recall,
                        "seconds": round(time.time() - start),
                        "manual_grade": None})   # to fill by hand: 0, 1 or 2
        shown = "n/a (no event expected)" if recall is None else f"{recall:.0%}"
        print(f"[{i:2}/{len(test_set)}] {shown:>24} | {item['question']}")
    return results


def print_summary(results):
    """Average recall@5, overall and per category."""
    scored = [r for r in results if r["recall_at_5"] is not None]
    mean = sum(r["recall_at_5"] for r in scored) / len(scored)
    print(f"\nMean recall@5 on {len(scored)} questions with expected events: {mean:.0%}")
    print(f"Mean time per question: {sum(r['seconds'] for r in results) / len(results):.0f} s")
    for r in results:
        if r["recall_at_5"] is not None and r["recall_at_5"] < 1:
            missing = [t for t in r["expected_titles"] if t not in r["found_titles"]]
            print(f"  missed for « {r['question']} »: {missing[:3]}")


def run_ragas(results):
    """Score each answer with Ragas. Mistral 7B judges itself: slow, read with caution."""
    from openai import OpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import llm_factory
    from ragas.metrics import (FactualCorrectness, Faithfulness,
                               LLMContextPrecisionWithReference, LLMContextRecall)
    from ragas.run_config import RunConfig

    client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")  # no real key
    judge = llm_factory("mistral", provider="openai", client=client)
    dataset = EvaluationDataset.from_list([
        {"user_input": r["question"], "retrieved_contexts": r["contexts"],
         "response": r["answer"], "reference": r["reference"]}
        for r in results])
    metrics = [
        # Retrieval (FAISS)
        LLMContextRecall(),                  # are the facts of the reference in the contexts?
        LLMContextPrecisionWithReference(),  # are the useful contexts ranked first?
        # Generation (Mistral)
        Faithfulness(),                      # is every claim of the answer supported by the contexts?
        # precision mode: are the claims of the answer confirmed by the reference?
        # (not f1: the reference lists ALL good events, the bot can only cite 5)
        FactualCorrectness(mode="precision"),
    ]
    scores = evaluate(dataset, metrics=metrics, llm=judge,
                      run_config=RunConfig(timeout=600, max_workers=1))
    table = scores.to_pandas()
    score_columns = [c for c in table.columns            # one column per metric
                     if c not in ("user_input", "retrieved_contexts", "response", "reference")]
    print(table[["user_input"] + score_columns].to_string())
    print(table[score_columns].mean())
    for r, (_, row) in zip(results, table.iterrows()):
        for column in score_columns:
            r[f"ragas_{column}"] = row[column]


def main():
    test_set = json.loads(TEST_SET.read_text(encoding="utf-8"))
    results = run_chatbot(test_set)
    print_summary(results)
    if "--ragas" in sys.argv:
        run_ragas(results)
    RESULTS.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str),
                       encoding="utf-8")
    print(f"\nSaved: {RESULTS}")


if __name__ == "__main__":
    main()

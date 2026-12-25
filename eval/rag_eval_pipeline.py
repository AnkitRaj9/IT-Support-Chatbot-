import json
from collections import defaultdict

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)

from src.rag_project.rag_pipeline import RagPipeline

load_dotenv()

GOLDEN_PATH = "golden_data/retriver_golden.json"   # same golden set as the retriever eval
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


def run(rag):
    # 1. LOAD the golden questions
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        goldens = json.load(f)

    # 2. RUN THE REAL PIPELINE for each question (retrieve -> rerank -> generate)
    test_cases = []
    for g in goldens:
        result = rag.invoke(g["query"])

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=result["answer"],        # what the generator wrote
                retrieval_context=result["context"],   # what the retriever returned
                expected_output=g["ideal_answer"],     # not used by these 3 metrics, kept for reference
            )
        )

    # 3. THE THREE RAG-TRIAD METRICS
    metrics = [
        ContextualRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    # 4. EVALUATE
    return evaluate(test_cases=test_cases, metrics=metrics)


def print_summary(result, goldens_path=GOLDEN_PATH):
    scores = defaultdict(list)
    passed = defaultdict(int)

    for tr in result.test_results:
        for m in tr.metrics_data:
            scores[m.name].append(m.score)
            if m.success:
                passed[m.name] += 1

    table = Table(title="Aggregate Metrics (rag_pipeline)")
    table.add_column("Metric")
    table.add_column("Average Score")
    table.add_column("Pass Rate")
    table.add_column("Total")

    for name, vals in scores.items():
        total = len(vals)
        table.add_row(
            name,
            f"{sum(vals) / total:.2f}",
            f"{passed[name] / total:.2%} | passed={passed[name]} | failed={total - passed[name]}",
            str(total),
        )

    Console().print(table)

    # show the reason for every failed metric so you know what to fix
    for i, tr in enumerate(result.test_results):
        for m in tr.metrics_data:
            if not m.success:
                print(f"\nFAILED | case {i} | {m.name} | score={m.score}")
                print(f"Input:  {tr.input}")
                print(f"Reason: {m.reason}")


if __name__ == "__main__":
    rag = RagPipeline()          # built once, reused for all questions
    result = run(rag)
    print_summary(result)
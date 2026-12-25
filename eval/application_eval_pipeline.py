import json
from collections import defaultdict

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from deepeval import evaluate
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric

from src.rag_project.rag_workflow import ask

load_dotenv()

GOLDEN_PATH = "golden_data/application_golden.json"
JUDGE_MODEL = "gpt-4o-mini"
THRESHOLD = 0.7


def build_metrics():
    # CORRECTNESS: judges truth, not coverage or length
    correctness = GEval(
        name="Correctness",
        evaluation_steps=[
            "Compare only the factual claims in the actual output against the expected output.",
            "A claim is wrong only if it CONTRADICTS the expected output or is factually false. Judge truth, not completeness.",
            "A factually accurate answer must score at least 0.9 even if it is shorter or covers fewer points than the expected output.",
            "Do NOT deduct for brevity, missing elaboration, or omitted points. Omissions are not errors here.",
            "Additional correct information must NEVER lower the score.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="All stated claims are factually correct and consistent. No contradictions. Brevity is fine."),
            Rubric(score_range=(5, 8), expected_outcome="Mostly correct but one minor inaccuracy."),
            Rubric(score_range=(0, 4), expected_outcome="Contains a clear factual error or a claim that contradicts the expected output."),
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=THRESHOLD,
        model=JUDGE_MODEL,
        strict_mode=False,
    )

    # COMPLETENESS: judges coverage, not correctness
    completeness = GEval(
        name="Completeness",
        evaluation_steps=[
            "Identify the key points contained in the expected output.",
            "Check how many of those key points are addressed in the actual output.",
            "Penalize the actual output for each key point from the expected output that it omits or only partially covers.",
            "Judge coverage only. Do NOT lower the score because a covered point is stated incorrectly. Factual correctness is judged separately.",
            "Do NOT penalize the actual output for adding extra information beyond the expected output.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="Addresses essentially all key points in the expected output."),
            Rubric(score_range=(5, 8), expected_outcome="Covers the main key points but misses one or more."),
            Rubric(score_range=(0, 4), expected_outcome="Misses several key points; only partially covers the expected output."),
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=THRESHOLD,
        model=JUDGE_MODEL,
        strict_mode=False,
    )

    return [correctness, completeness]


def run():
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        goldens = json.load(f)

    # 1. run the REAL workflow for every question
    test_cases, meta = [], []
    for g in goldens:
        result = ask(g["question"])
        test_cases.append(
            LLMTestCase(
                input=g["question"],
                actual_output=result["answer"],
                expected_output=g["ideal_answer"],
            )
        )
        meta.append(
            {
                "id": g["id"],
                "expected_source": g["expected_source"],
                "actual_source": result["source"],
            }
        )

    # 2. score with DeepEval
    result = evaluate(test_cases=test_cases, metrics=build_metrics())
    return result, meta


def print_summary(result, meta):
    console = Console()

    # --- table 1: overall scores ---
    scores, passed = defaultdict(list), defaultdict(int)
    for tr in result.test_results:
        for m in tr.metrics_data:
            scores[m.name].append(m.score)
            if m.success:
                passed[m.name] += 1

    t1 = Table(title="Aggregate Metrics (application level)")
    for col in ["Metric", "Average Score", "Pass Rate", "Total"]:
        t1.add_column(col)
    for name, vals in scores.items():
        total = len(vals)
        t1.add_row(
            name,
            f"{sum(vals) / total:.2f}",
            f"{passed[name] / total:.2%} | passed={passed[name]} | failed={total - passed[name]}",
            str(total),
        )
    console.print(t1)

    # --- table 2: scores split by the path the question should take ---
    by_source = defaultdict(lambda: defaultdict(list))
    for m_info, tr in zip(meta, result.test_results):
        for m in tr.metrics_data:
            by_source[m_info["expected_source"]][m.name].append(m.score)

    t2 = Table(title="Scores by expected source")
    t2.add_column("Expected source")
    t2.add_column("Questions")
    t2.add_column("Correctness")
    t2.add_column("Completeness")
    for source, metrics in by_source.items():
        c, p = metrics["Correctness"], metrics["Completeness"]
        t2.add_row(source, str(len(c)), f"{sum(c)/len(c):.2f}", f"{sum(p)/len(p):.2f}")
    console.print(t2)

    # --- table 3: did the workflow take the expected path? ---
    t3 = Table(title="Source check")
    for col in ["ID", "Expected", "Actual", "Match"]:
        t3.add_column(col)
    hits = 0
    for m_info in meta:
        ok = m_info["expected_source"] == m_info["actual_source"]
        hits += ok
        t3.add_row(
            m_info["id"],
            m_info["expected_source"],
            m_info["actual_source"],
            "yes" if ok else "NO",
        )
    console.print(t3)
    console.print(f"Source match: {hits}/{len(meta)}")

    # --- failed cases with the judge's reason ---
    for m_info, tr in zip(meta, result.test_results):
        for m in tr.metrics_data:
            if not m.success:
                print(f"\nFAILED | {m_info['id']} | {m.name} | score={m.score:.2f}")
                print(f"Question: {tr.input}")
                print(f"Reason  : {m.reason}")


if __name__ == "__main__":
    result, meta = run()
    print_summary(result, meta)
import math
import time
from collections import defaultdict

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from src.rag_project.rag_workflow import app, ANSWER_NODES, FIXED_NODES

load_dotenv()

# ---------- CONFIG ----------
# (expected_source, question). Two questions per path.
QUESTIONS = [
    ("knowledge_base", "my vpn is not connecting, what should i try?"),
    ("knowledge_base", "Which MFA methods are approved and where is MFA required?"),
    ("insufficient_evidence", "How long does my account stay locked?"),
    ("insufficient_evidence", "What is the response time target for a P1 ticket?"),
    ("web", "What is the current LangChain Tavily package for Python?"),
    ("web", "What does the acronym MFA stand for in security?"),
    ("direct", "hello, how are you?"),
    ("direct", "thanks, that helped a lot!"),
]

REPEATS = 3        # measured runs per question (web runs spend Tavily credits)
WARMUP_RUNS = 2    # discarded runs, so the retriever and connections are already loaded

# SLOs in milliseconds, per path: (first-token p95, full-answer p95).
# These are starting guesses. Run once, look at your real numbers, then set targets you accept.
SLO = {
    "direct":                (2000, 4000),
    "knowledge_base":        (6000, 12000),
    "insufficient_evidence": (6000, 8000),
    "web":                   (10000, 18000),
}


# ---------- HELPERS ----------
def percentile(values, p):
    values = sorted(v for v in values if not math.isnan(v))
    if not values:
        return float("nan")
    k = (len(values) - 1) * (p / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return values[int(k)]
    return values[lo] * (hi - k) + values[hi] * (k - lo)


def fresh_state(q):
    return {
        "question": q, "current_query": q, "route": "", "scope": "",
        "kb_docs": [], "kb_grade": "", "web_results": "", "web_grade": "",
        "context": [], "answer": "", "source_used": "", "retry_count": 0,
        "off_topic": False,
    }


def timed_run(question):
    """Run the workflow once. Returns total ms, first-token ms, per-node ms, source, answer length."""
    state = fresh_state(question)
    t0 = time.perf_counter()
    last = t0
    first = None
    node_ms = {}

    for mode, payload in app.stream(state, stream_mode=["messages", "updates"]):
        now = time.perf_counter()

        if mode == "messages":
            chunk, meta = payload
            if meta.get("langgraph_node") in ANSWER_NODES and chunk.content and first is None:
                first = now                       # first visible token
        else:
            for node, changes in payload.items():
                # time since the previous node finished = this node's duration
                node_ms[node] = node_ms.get(node, 0) + (now - last) * 1000
                last = now
                state.update(changes)
                if first is None and (node in FIXED_NODES or node in ANSWER_NODES):
                    first = now                   # fixed message, or answer that did not stream

    total = (time.perf_counter() - t0) * 1000
    return {
        "total": total,
        "ttft": (first - t0) * 1000 if first else float("nan"),
        "nodes": node_ms,
        "source": state["source_used"],
        "answer_len": len(state["answer"]),
    }


def stats(values):
    v = [x for x in values if not math.isnan(x)]
    return {
        "n": len(v), "mean": sum(v) / len(v), "p50": percentile(v, 50),
        "p95": percentile(v, 95), "max": max(v),
    }


# ---------- BENCHMARK ----------
def benchmark():
    print(f"Warming up ({WARMUP_RUNS} runs, discarded)...")
    for _, q in QUESTIONS[:WARMUP_RUNS]:
        timed_run(q)

    by_path = defaultdict(lambda: {"total": [], "ttft": [], "len": [], "mismatch": 0, "runs": 0})
    by_node = defaultdict(list)

    print("Measuring...")
    for expected, q in QUESTIONS:
        for _ in range(REPEATS):
            r = timed_run(q)
            g = by_path[expected]
            g["total"].append(r["total"])
            g["ttft"].append(r["ttft"])
            g["len"].append(r["answer_len"])
            g["runs"] += 1
            g["mismatch"] += int(r["source"] != expected)
            for node, ms in r["nodes"].items():
                by_node[node].append(ms)
    return by_path, by_node


# ---------- REPORT ----------
def report(by_path, by_node):
    console = Console()

    t1 = Table(title="Latency by path (milliseconds)")
    for col in ["Path", "Runs", "Metric", "Mean", "p50", "p95", "Max", "SLO p95", "Verdict"]:
        t1.add_column(col)
    for path in ["direct", "knowledge_base", "insufficient_evidence", "web"]:
        if path not in by_path:
            continue
        g = by_path[path]
        ttft_slo, total_slo = SLO[path]
        for label, values, budget in [("first token", g["ttft"], ttft_slo),
                                      ("full answer", g["total"], total_slo)]:
            s = stats(values)
            t1.add_row(path, str(g["runs"]), label, f"{s['mean']:.0f}", f"{s['p50']:.0f}",
                       f"{s['p95']:.0f}", f"{s['max']:.0f}", str(budget),
                       "PASS" if s["p95"] <= budget else "FAIL")
    console.print(t1)

    t2 = Table(title="Where the time goes: average per node (milliseconds)")
    for col in ["Node", "Runs", "Mean", "p95", "Max"]:
        t2.add_column(col)
    for node, values in sorted(by_node.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        s = stats(values)
        t2.add_row(node, str(s["n"]), f"{s['mean']:.0f}", f"{s['p95']:.0f}", f"{s['max']:.0f}")
    console.print(t2)

    print("\nAverage answer length (latency grows with output length):")
    for path, g in by_path.items():
        print(f"  {path:<22} {sum(g['len']) / len(g['len']):.0f} chars")

    bad = {p: g["mismatch"] for p, g in by_path.items() if g["mismatch"]}
    if bad:
        print("\nWARNING: some runs took a different path than expected (their timings are mixed in):")
        for p, n in bad.items():
            print(f"  expected {p}: {n} of {by_path[p]['runs']} runs ended on another source")


if __name__ == "__main__":
    by_path, by_node = benchmark()
    report(by_path, by_node)
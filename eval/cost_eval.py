from collections import defaultdict

from dotenv import load_dotenv
from langchain_core.callbacks import UsageMetadataCallbackHandler
from rich.console import Console
from rich.table import Table

from src.rag_project.rag_workflow import app
from src.rag_project.state import AgentState

load_dotenv()

# ---------- CONFIG ----------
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

REPEATS = 2   # token counts are near-stable at temperature 0, so few repeats are enough

# Prices: USD per 1M tokens for gpt-4o-mini. CHECK THESE on the provider's pricing page.
PRICE_INPUT_PER_1M = 0.15
PRICE_CACHED_INPUT_PER_1M = 0.075
PRICE_OUTPUT_PER_1M = 0.60

# Tavily bills per search (credits). CHECK your plan and set your real cost per search.
TAVILY_COST_PER_SEARCH_USD = 0.008

# Business knobs: set these to your reality.
QUERIES_PER_DAY = 1000
USD_TO_INR = 88.0          # approximate, update to the current rate
TRAFFIC_MIX = {           # share of real traffic per path (must add up to 1.0)
    "knowledge_base": 0.60,
    "insufficient_evidence": 0.15,
    "direct": 0.15,
    "web": 0.10,
}
COST_BUDGET_PER_QUERY_USD = 0.0010   # pass/fail line for the weighted average


# ---------- HELPERS ----------
def fresh_state(q):
    state = {
        "question": q, "current_query": q, "route": "", "scope": "",
        "kb_docs": [], "kb_grade": "", "web_results": "", "web_grade": "",
        "context": [], "answer": "", "source_used": "", "retry_count": 0,
    }
    if "off_topic" in AgentState.__annotations__:
        state["off_topic"] = False
    return state


def snapshot(cb):
    """Total (input, output, cached) tokens counted so far across every model call."""
    i = o = c = 0
    for u in cb.usage_metadata.values():
        i += u.get("input_tokens", 0)
        o += u.get("output_tokens", 0)
        c += (u.get("input_token_details") or {}).get("cache_read", 0) or 0
    return i, o, c


def cost_usd(inp, out, cached):
    uncached = max(inp - cached, 0)
    return (uncached / 1e6 * PRICE_INPUT_PER_1M
            + cached / 1e6 * PRICE_CACHED_INPUT_PER_1M
            + out / 1e6 * PRICE_OUTPUT_PER_1M)


def measure(question):
    """Run the workflow once and return tokens, cost, per-node tokens and the final source."""
    cb = UsageMetadataCallbackHandler()
    state = fresh_state(question)
    prev = (0, 0, 0)
    node_tokens = defaultdict(lambda: [0, 0, 0])
    searches = 0

    for update in app.stream(state, stream_mode="updates", config={"callbacks": [cb]}):
        for node, changes in update.items():
            cur = snapshot(cb)
            for k in range(3):
                node_tokens[node][k] += cur[k] - prev[k]
            prev = cur
            if node == "search_web":
                searches += 1
            state.update(changes)

    inp, out, cached = snapshot(cb)
    llm_cost = cost_usd(inp, out, cached)
    return {
        "input": inp, "output": out, "cached": cached,
        "llm_cost": llm_cost,
        "search_cost": searches * TAVILY_COST_PER_SEARCH_USD,
        "total": llm_cost + searches * TAVILY_COST_PER_SEARCH_USD,
        "nodes": node_tokens,
        "source": state["source_used"],
    }


# ---------- BENCHMARK ----------
def benchmark():
    by_path = defaultdict(list)
    by_node = defaultdict(lambda: {"cost": 0.0, "runs": 0})
    mismatches = defaultdict(int)

    print("Measuring token usage...")
    for expected, q in QUESTIONS:
        for _ in range(REPEATS):
            r = measure(q)
            by_path[expected].append(r)
            mismatches[expected] += int(r["source"] != expected)
            for node, (i, o, c) in r["nodes"].items():
                by_node[node]["cost"] += cost_usd(i, o, c)
                by_node[node]["runs"] += 1
    return by_path, by_node, mismatches


# ---------- REPORT ----------
def report(by_path, by_node, mismatches):
    console = Console()

    t1 = Table(title="Cost per query by path")
    for col in ["Path", "Runs", "Avg in tok", "Avg out tok", "Avg cached",
                "LLM $", "Search $", "Total $", "Min $", "Max $", "Rs"]:
        t1.add_column(col)

    path_avg = {}
    for path in ["direct", "knowledge_base", "insufficient_evidence", "web"]:
        rows = by_path.get(path)
        if not rows:
            continue
        n = len(rows)
        avg = lambda k: sum(r[k] for r in rows) / n
        path_avg[path] = avg("total")
        t1.add_row(
            path, str(n), f"{avg('input'):.0f}", f"{avg('output'):.0f}", f"{avg('cached'):.0f}",
            f"{avg('llm_cost'):.6f}", f"{avg('search_cost'):.6f}", f"{avg('total'):.6f}",
            f"{min(r['total'] for r in rows):.6f}", f"{max(r['total'] for r in rows):.6f}",
            f"{avg('total') * USD_TO_INR:.4f}",
        )
    console.print(t1)

    t2 = Table(title="Where the LLM cost goes: average per node (USD)")
    for col in ["Node", "Avg $ when it runs", "Times run"]:
        t2.add_column(col)
    for node, d in sorted(by_node.items(), key=lambda kv: -kv[1]["cost"] / kv[1]["runs"]):
        t2.add_row(node, f"{d['cost'] / d['runs']:.6f}", str(d["runs"]))
    console.print(t2)

    # weighted by your expected traffic mix
    weighted = sum(path_avg.get(p, 0) * share for p, share in TRAFFIC_MIX.items())
    daily = weighted * QUERIES_PER_DAY
    monthly = daily * 30

    print("\n" + "=" * 70)
    print(f"Weighted average cost / query : ${weighted:.6f}   (Rs {weighted * USD_TO_INR:.4f})")
    print(f"Traffic mix used              : {TRAFFIC_MIX}")
    print(f"Projection at {QUERIES_PER_DAY} queries/day:")
    print(f"   per day   : ${daily:9.2f}   (Rs {daily * USD_TO_INR:9.2f})")
    print(f"   per month : ${monthly:9.2f}   (Rs {monthly * USD_TO_INR:9.2f})")
    verdict = "PASS" if weighted <= COST_BUDGET_PER_QUERY_USD else "FAIL"
    print(f"BUDGET: <= ${COST_BUDGET_PER_QUERY_USD:.6f} per query -> ${weighted:.6f}   [{verdict}]")
    print("=" * 70)

    bad = {p: n for p, n in mismatches.items() if n}
    if bad:
        print("\nWARNING: some runs ended on a different path than expected:")
        for p, n in bad.items():
            print(f"  expected {p}: {n} runs ended on another source (costs are mixed in)")

    print("\nNot included: OpenAI query embeddings (a few tokens per query), Pinecone read and")
    print("rerank charges, hosting, and any judge-model cost from the eval files.")


if __name__ == "__main__":
    by_path, by_node, mismatches = benchmark()
    report(by_path, by_node, mismatches)
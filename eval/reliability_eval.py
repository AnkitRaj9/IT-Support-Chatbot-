import json
import time
import urllib.error
import urllib.request
from collections import defaultdict

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from src.rag_project.rag_workflow import ask

load_dotenv()

# ---------- CONFIG ----------
QUESTIONS = [
    ("knowledge_base", "my vpn is not connecting, what should i try?"),
    ("knowledge_base", "Which MFA methods are approved and where is MFA required?"),
    ("insufficient_evidence", "How long does my account stay locked?"),
    ("web", "What is the current LangChain Tavily package for Python?"),
    ("direct", "hello, how are you?"),
]

REPEATS = 4            # runs per question (web runs spend Tavily credits)
MAX_RETRIES = 2
BACKOFF_BASE_S = 0.5

# Optional: test the running server too. Start uvicorn first, or set to None to skip.
API_URL = "http://localhost:8000"
API_REPEATS = 5

SUCCESS_TARGET = 99.0        # % of runs that must be valid
FIRST_ATTEMPT_TARGET = 95.0  # % that must succeed without a retry


# ---------- TRACKER ----------
class Tracker:
    def __init__(self):
        self.calls = 0
        self.valid = 0             # no exception and a valid result
        self.hard_failures = 0     # exception after all retries
        self.silent_failures = 0   # ran, but empty answer or wrong path
        self.retries = 0
        self.first_try_ok = 0
        self.errors = defaultdict(int)


def valid_result(r, expected):
    return bool(r and r.get("answer", "").strip()) and r.get("source") == expected


def run_with_retries(fn, expected, t):
    t.calls += 1
    for attempt in range(MAX_RETRIES + 1):
        try:
            r = fn()
        except Exception as e:
            t.errors[type(e).__name__] += 1
            if attempt < MAX_RETRIES:
                t.retries += 1
                time.sleep(BACKOFF_BASE_S * (2 ** attempt))
                continue
            t.hard_failures += 1
            return None

        if valid_result(r, expected):
            t.valid += 1
            if attempt == 0:
                t.first_try_ok += 1
        else:
            t.silent_failures += 1   # a wrong result is not retried: it is a quality problem
        return r


# ---------- WORKFLOW BENCHMARK ----------
def bench_workflow():
    by_path = defaultdict(Tracker)
    print("Measuring workflow reliability...")
    for expected, q in QUESTIONS:
        for _ in range(REPEATS):
            run_with_retries(lambda: ask(q), expected, by_path[expected])
    return by_path


# ---------- API BENCHMARK ----------
def post(path, body, timeout=60):
    req = urllib.request.Request(
        API_URL + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def bench_api():
    results = {"health": None, "chat_ok": 0, "chat_total": 0, "bad_input": {}}
    print("Measuring API reliability...")

    try:
        with urllib.request.urlopen(API_URL + "/health", timeout=10) as r:
            results["health"] = (r.status == 200)
    except Exception:
        results["health"] = False
        return results            # server is not running: skip the rest

    for _ in range(API_REPEATS):
        results["chat_total"] += 1
        try:
            status, body = post("/chat", {"question": "my vpn is not connecting, what should i try?"})
            if status == 200 and json.loads(body).get("answer", "").strip():
                results["chat_ok"] += 1
        except Exception:
            pass

    # bad input must be rejected cleanly (4xx), never crash (5xx) or hang
    bad = {
        "empty question": {"question": ""},
        "1001 characters": {"question": "a" * 1001},
        "missing field": {},
    }
    for label, body in bad.items():
        try:
            status, _ = post("/chat", body, timeout=15)
        except Exception:
            status = "no response"
        results["bad_input"][label] = status
    return results


# ---------- REPORT ----------
def report(by_path, api):
    console = Console()

    t1 = Table(title="Workflow reliability by path")
    for col in ["Path", "Calls", "Valid", "Hard fail", "Silent fail", "Retries",
                "Success %", "First-try %"]:
        t1.add_column(col)

    total = Tracker()
    for path in ["direct", "knowledge_base", "insufficient_evidence", "web"]:
        t = by_path.get(path)
        if not t:
            continue
        t1.add_row(path, str(t.calls), str(t.valid), str(t.hard_failures), str(t.silent_failures),
                   str(t.retries), f"{100 * t.valid / t.calls:.1f}", f"{100 * t.first_try_ok / t.calls:.1f}")
        for f in ["calls", "valid", "hard_failures", "silent_failures", "retries", "first_try_ok"]:
            setattr(total, f, getattr(total, f) + getattr(t, f))
        for k, v in t.errors.items():
            total.errors[k] += v
    console.print(t1)

    success = 100 * total.valid / total.calls if total.calls else 0
    first = 100 * total.first_try_ok / total.calls if total.calls else 0
    retry_rate = 100 * total.retries / total.calls if total.calls else 0

    print("\n" + "=" * 64)
    print(f"total requests    : {total.calls}")
    print(f"success rate      : {success:.2f}%   (target {SUCCESS_TARGET}%)   "
          f"[{'PASS' if success >= SUCCESS_TARGET else 'FAIL'}]")
    print(f"first-attempt rate: {first:.2f}%   (target {FIRST_ATTEMPT_TARGET}%)   "
          f"[{'PASS' if first >= FIRST_ATTEMPT_TARGET else 'FAIL'}]")
    print(f"retries per call  : {retry_rate:.2f}%")
    if total.errors:
        print("exceptions seen   :", dict(total.errors))
    print("=" * 64)

    if api is not None:
        print("\nAPI checks")
        if not api["health"]:
            print("  /health failed or the server is not running. API checks skipped.")
        else:
            print(f"  /health                : ok")
            print(f"  /chat valid replies    : {api['chat_ok']}/{api['chat_total']}")
            for label, status in api["bad_input"].items():
                ok = isinstance(status, int) and 400 <= status < 500
                print(f"  bad input ({label:<16}): {status}   [{'PASS' if ok else 'FAIL'}]")

    print("\nHow to read the failures:")
    print("  Hard fail   = an exception after all retries (network, key, rate limit, crash).")
    print("  Silent fail = it ran but the answer was empty or took the wrong path. For the web")
    print("                path this often means Tavily failed and the bot fell back politely.")


if __name__ == "__main__":
    by_path = bench_workflow()
    api = bench_api() if API_URL else None
    report(by_path, api)
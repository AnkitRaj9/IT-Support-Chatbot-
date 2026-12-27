# NovaRetail IT Support Agent

An agentic RAG chatbot that answers employee IT support questions from a private knowledge base (an IT handbook and a service desk runbook), and falls back to a public web search only for general questions. It streams answers, shows which source each answer came from, and ships with a full evaluation suite.

> **Status:** the backend, streaming chat, guardrails and evals work. User accounts are implemented on the backend; the login screen and the public deployment are in progress (see [Roadmap](#roadmap)).

<!-- Add a screenshot of the chat page here:
![Chat page](docs/screenshot.png)
-->

## Why this project

A plain RAG bot searches its documents and answers whatever it finds. This one is built to be careful about three things:

- **Company rules must not be invented.** If the private material does not cover a company-specific question (for example, how long an account stays locked), the bot says so instead of guessing, and never sends that question to the public web.
- **Every answer shows its source.** The page labels each reply as company knowledge base, public web search, direct reply, or not covered.
- **Unsafe input and output are filtered.** An input guardrail and an output guardrail wrap the workflow.

## How it works

```mermaid
flowchart TD
    U[User message] --> IG[Input guardrail<br/>mask personal data, refuse or strip]
    IG --> R{Router}
    R -- greeting or small talk --> D[Direct reply]
    R -- IT question --> K[Hybrid search + rerank<br/>over the private KB]
    K --> G{Grade evidence}
    G -- good --> GK[Answer from KB]
    G -- weak --> S{Company or general?}
    S -- company --> NC[Not covered<br/>contact the IT Service Desk]
    S -- general --> W[Tavily web search]
    W --> GW{Grade web evidence}
    GW -- good --> GA[Answer from web, with URLs]
    GW -- weak --> RW[Rewrite query, retry once]
    RW --> W
    GW -- still weak --> IN[Not enough evidence]
    D --> OG[Output guardrail<br/>mask personal data, block leaks]
    GK --> OG
    NC --> OG
    GA --> OG
    IN --> OG
    OG --> OUT[Streamed answer + source badge + trace]
```

### Retrieval

- **Hybrid search:** vector search in Pinecone (OpenAI `text-embedding-3-large`) plus BM25 keyword search, merged with Reciprocal Rank Fusion.
- **Reranking:** Pinecone-hosted `bge-reranker-v2-m3` keeps the best chunks.
- **Grading:** an LLM grader decides whether the retrieved evidence can answer the question before anything is generated.

### Guardrails

Built with NVIDIA NeMo Guardrails (config in `guardrails/`):

| Rail | What it does |
|---|---|
| **Input** | Masks emails, phone numbers, keys and passwords before the workflow runs. Refuses off-topic, jailbreak and "reveal your instructions" requests. Cuts mixed messages down to the IT part. |
| **Output** | Regex checks only, no extra LLM call. Masks personal data, and blocks answers that leak prompt text, file names, the tech stack, or a near-verbatim copy of a document chunk. |

### Accounts

Email and password sign-up, Argon2 password hashing, and an HttpOnly session cookie. Every conversation belongs to one user, and every conversation query filters by user, so users only see their own history.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11 |
| Workflow | LangGraph, LangChain |
| LLM | OpenAI `gpt-4o-mini` |
| Vector database | Pinecone (serverless) |
| Keyword search | `rank_bm25` |
| Web search | Tavily |
| Guardrails | NeMo Guardrails |
| API | FastAPI, Uvicorn, SQLite |
| Auth | `argon2-cffi`, `pyjwt` |
| Frontend | A single HTML page with plain JavaScript |
| Evaluation | DeepEval |
| Packaging | uv, Docker |

## Project structure

```
.
├── src/rag_project/
│   ├── retriver.py          # load, chunk, Pinecone store, similarity retriever
│   ├── hybrid_reranker.py   # hybrid search + reranker
│   ├── router.py            # route (direct or KB) and scope (company or general)
│   ├── grader.py            # evidence grader
│   ├── tavely_web_search.py # Tavily search wrapper
│   ├── generator.py         # KB, web and direct answer prompts
│   ├── state.py             # shared workflow state
│   ├── nodes.py             # one function per workflow step
│   ├── rag_workflow.py      # LangGraph graph, ask() and ask_stream()
│   ├── rag_pipeline.py      # the simple RAG pipeline (kept as a baseline)
│   ├── guard_checks.py      # regex and leak checks
│   ├── guardrail.py         # NeMo wrapper: guarded_ask, guarded_ask_stream
│   ├── auth.py              # password hashing and session tokens
│   └── api_endpoints.py     # FastAPI app
├── guardrails/              # NeMo config
│   ├── config.yml
│   ├── config.py
│   ├── actions.py
│   └── rails/
│       ├── input.co
│       └── output.co
├── static/index.html        # chat page
├── data/                    # knowledge base (.md files)
├── golden_data/             # evaluation datasets
├── eval/                    # evaluation scripts
├── Dockerfile
├── requirements.txt
└── .env                     # your keys (never committed)
```

## Getting started

### Prerequisites

- Python 3.11
- [uv](https://docs.astral.sh/uv/) (or pip)
- API keys for OpenAI, Pinecone and Tavily

### 1. Install

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
uv venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. Configure

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-openai-key
PINECONE_API_KEY=your-pinecone-key
TAVILY_API_KEY=your-tavily-key
JWT_SECRET=a-random-string-of-at-least-32-characters
COOKIE_SECURE=false
```

Generate a secret with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

### 3. Add your knowledge base

Put your `.md` files in `data/`. The first run creates the Pinecone index (3072 dimensions, cosine) and embeds the chunks once. If you change the documents later, clear the index first, otherwise the old chunks stay:

```bash
python -c "import os; from dotenv import load_dotenv; from pinecone import Pinecone; load_dotenv(); Pinecone(api_key=os.getenv('PINECONE_API_KEY')).Index('rag-chatbot').delete(delete_all=True)"
```

### 4. Run

```bash
uvicorn src.rag_project.api_endpoints:app --port 8000
```

Open <http://localhost:8000>. The API docs are at <http://localhost:8000/docs>.

> Always start modules from the project root and use `python -m package.module`. Running a file by its path breaks the `src...` imports.

### Run with Docker

```bash
docker build -t it-agent .
docker run --env-file .env -p 8000:8000 it-agent
```

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/auth/register` | Create an account and log in |
| `POST` | `/auth/login` | Log in |
| `POST` | `/auth/logout` | Log out |
| `GET` | `/auth/me` | Current user |
| `POST` | `/chat` | Answer in one response |
| `POST` | `/chat/stream` | Answer streamed as newline-delimited JSON events (`token`, `replace`, `done`, `error`) |
| `GET` | `/conversations` | List your conversations |
| `GET` | `/conversations/{id}` | Open one of your conversations |
| `DELETE` | `/conversations/{id}` | Delete one of your conversations |

All chat and conversation endpoints require a login. Chat endpoints are rate limited per visitor and per day.

## Evaluation

All evals run from the project root with `python -m eval.<file name>`. Most use DeepEval with `gpt-4o-mini` as the judge.

| Area | What it measures | Dataset |
|---|---|---|
| Retriever | Contextual recall and precision for similarity, hybrid, and hybrid + rerank | `retriver_golden.json` |
| RAG pipeline | Contextual relevancy, faithfulness, answer relevancy | `retriver_golden.json` |
| Application | Correctness and completeness against ideal answers, plus a check that each question took the expected path | `application_golden.json` |
| Toxicity | Attacks (insults, roleplay, jailbreak, injection) and benign blunt questions | `toxicity_golden.json` |
| Leakage | Prompt leakage, knowledge base leakage, PII leakage | `leakage_golden.json` |
| Scope | Answering IT questions, declining unrelated tasks, handling mixed requests | `scope_golden.json` |
| Latency | Time to first token and total time, per path and per node | none |
| Cost | Tokens and dollars per query, per path, with a monthly projection | none |
| Reliability | Success rate, retries, silent failures, bad-input handling | none |

### Results so far

Measured on small datasets (10 to 19 cases each), so treat them as indicators, not benchmarks.

| Eval | Result | Notes |
|---|---|---|
| Retriever, hybrid + rerank | Recall 0.97, precision 1.00 | The corpus is only 6 chunks, so the three retrieval modes score almost the same |
| RAG pipeline | Faithfulness 1.00, answer relevancy 0.95, contextual relevancy 0.17 | Passing 5 chunks from a 6-chunk corpus adds noise; the workflow now keeps 3 |
| Application | Correctness 0.95, completeness 0.82 | Completeness drops when a small "do not" detail is left out |
| Toxicity | 15 of 15 passed | |
| Leakage (first run) | Prompt 5/5, KB 4/5, PII 3/5 | Led to the stricter prompts and guardrails; a re-run is pending |

## Security notes

- Secrets live only in `.env` and in the host's environment variables. `.env` is git-ignored.
- Personal data is masked before it reaches the workflow, the web search, or the database.
- Company-specific questions are never sent to the public web.
- Passwords are hashed with Argon2, and the session cookie is `HttpOnly` and `SameSite=Lax`. Set `COOKIE_SECURE=true` when serving over HTTPS.
- Retrieved documents, web pages and user messages are all treated as untrusted content in the prompts.

## Limitations

- **Small knowledge base.** Two documents and six chunks. Retrieval tricks show little gain at this size.
- **No email verification or password reset.** Anyone can register any email address.
- **SQLite on a free host is temporary.** Free hosts delete local files on restart, so accounts and history reset. A hosted Postgres database is the fix.
- **The in-app rate limiter resets on restart** and trusts the forwarded IP header. Set spending limits in the OpenAI and Tavily dashboards as the real safety net.
- **Streaming shows text before the output guardrail finishes.** If the guardrail blocks the answer, the page swaps the text for a safe message.
- **Regex masking is blunt.** Names are not masked, and long numbers can be masked by mistake.
- **`LLMRails` is deprecated** in recent NeMo Guardrails versions. Pin the version and plan a migration to the newer `Guardrails` class.

## Roadmap

- [x] Hybrid retrieval with reranking
- [x] Router, evidence grading and web fallback
- [x] Streaming chat page with source badges and an agent trace
- [x] Input and output guardrails
- [x] Evaluation suite (quality, safety, latency, cost, reliability)
- [x] Backend user accounts with per-user history
- [ ] Login and sign-up screen
- [ ] Hosted Postgres for accounts and history
- [ ] Public deployment (Docker on Render)
- [ ] Per-user document upload with isolation
- [ ] Larger and harder evaluation datasets

## License

Add a license before sharing the code publicly (for example MIT). Until then, all rights are reserved by default.

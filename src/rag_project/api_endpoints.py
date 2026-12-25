import logging
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field


from src.rag_project.nodes import get_retriever
import json
from fastapi.responses import StreamingResponse
from src.rag_project.guardrail import guarded_ask, guarded_ask_stream, redact_pii


#for deployment 

import time
from collections import defaultdict, deque
from fastapi import FastAPI, HTTPException, Depends, Request
logger = logging.getLogger("rag_api")

# Project layout:
# project_root/
#   chat_history.db
#   static/
#   src/rag_project/api_endpoints.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = PROJECT_ROOT / "static"
DB_PATH = PROJECT_ROOT / "chat_history.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def db_connection():
    conn = get_connection()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_database():
    with db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL DEFAULT 'New conversation',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                source TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id) ON DELETE CASCADE
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages(conversation_id, id)
        """)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def create_conversation(title="New conversation"):
    now = utc_now()
    with db_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
            (title, now, now),
        )
        return cursor.lastrowid


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_database()
    # Warm up the retriever at startup, as in the original application.
    get_retriever()
    yield


app = FastAPI(title="NovaRetail IT Support Agent", lifespan=lifespan)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    conversation_id: Optional[int] = None


class ChatResponse(BaseModel):
    answer: str
    source: str
    path: list[str]
    conversation_id: int


class ConversationCreate(BaseModel):
    title: str = Field(default="New conversation", min_length=1, max_length=100)





_hits = defaultdict(deque)
PER_MINUTE = 10        # requests per visitor per minute
DAILY_CAP = 300        # total requests per day across all visitors
_day = {"date": None, "count": 0}


def rate_limit(request: Request):
    ip = (request.headers.get("x-forwarded-for") or request.client.host).split(",")[0].strip()
    now = time.time()
    q = _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= PER_MINUTE:
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute.")
    q.append(now)

    today = datetime.now(timezone.utc).date()
    if _day["date"] != today:
        _day["date"], _day["count"] = today, 0
    if _day["count"] >= DAILY_CAP:
        raise HTTPException(status_code=429, detail="Daily demo limit reached. Please try again tomorrow.")
    _day["count"] += 1


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/conversations")
def new_conversation(req: ConversationCreate = ConversationCreate()):
    conversation_id = create_conversation(req.title.strip() or "New conversation")
    return {"id": conversation_id, "title": req.title, "created_at": utc_now()}


@app.get("/conversations")
def list_conversations():
    with db_connection() as conn:
        rows = conn.execute("""
            SELECT
                c.id, c.title, c.created_at, c.updated_at,
                (SELECT content FROM messages
                 WHERE conversation_id = c.id
                 ORDER BY id DESC LIMIT 1) AS last_message
            FROM conversations c
            ORDER BY c.updated_at DESC, c.id DESC
        """).fetchall()
    return [dict(row) for row in rows]


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: int):
    with db_connection() as conn:
        conversation = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()

        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")

        messages = conn.execute("""
            SELECT id, role, content, source, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
        """, (conversation_id,)).fetchall()

    return {
        "conversation": dict(conversation),
        "messages": [dict(message) for message in messages],
    }


@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: int):
    with db_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM conversations WHERE id = ?", (conversation_id,)
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Conversation not found.")
    # The related messages are deleted automatically by ON DELETE CASCADE.
    return {"deleted": True, "conversation_id": conversation_id}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, _: None = Depends(rate_limit)):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    # Keep compatibility with clients that still POST /chat without an ID.
    conversation_id = req.conversation_id
    if conversation_id is None:
        conversation_id = create_conversation()
    else:
        with db_connection() as conn:
            exists = conn.execute(
                "SELECT id FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        if exists is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")

    now = utc_now()
    with db_connection() as conn:
        existing_messages = conn.execute(
            "SELECT COUNT(*) AS total FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()["total"]

        conn.execute("""
            INSERT INTO messages (conversation_id, role, content, created_at)
            VALUES (?, 'user', ?, ?)
        """, (conversation_id, question, now))

        # Use the first user message as the conversation title.
        if existing_messages == 0:
            title = question[:55] + ("…" if len(question) > 55 else "")
            conn.execute("""
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ?
            """, (title, now, conversation_id))
        else:
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )

    try:
        result = guarded_ask(question)
    except Exception:
        logger.exception("workflow failed")
        raise HTTPException(
            status_code=500,
            detail="Something went wrong while answering. Please try again.",
        )

    answer = result["answer"]
    source = result["source"]

    with db_connection() as conn:
        conn.execute("""
            INSERT INTO messages
                (conversation_id, role, content, source, created_at)
            VALUES (?, 'assistant', ?, ?, ?)
            """, (conversation_id, redact_pii(question)[0], now))
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (utc_now(), conversation_id),
        )

    return ChatResponse(
        answer=answer,
        source=source,
        path=result["path"],
        conversation_id=conversation_id,
    )

def _save_user_message(question: str, conversation_id):
    """Create or check the conversation, save the user message, return the conversation id."""
    if conversation_id is None:
        conversation_id = create_conversation()
    else:
        with db_connection() as conn:
            exists = conn.execute(
                "SELECT id FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        if exists is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")

    now = utc_now()
    with db_connection() as conn:
        total = conn.execute(
            "SELECT COUNT(*) AS total FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()["total"]

        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
            (conversation_id, question, now),
        )
        if total == 0:
            title = question[:55] + ("…" if len(question) > 55 else "")
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, now, conversation_id),
            )
        else:
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id)
            )
    return conversation_id


def _save_answer(conversation_id: int, answer: str, source: str):
    now = utc_now()
    with db_connection() as conn:
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, source, created_at) VALUES (?, 'assistant', ?, ?, ?)",
            (conversation_id, answer, source, now),
        )
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))


def _events(question: str, conversation_id: int):
    def line(obj):
        return json.dumps(obj) + "\n"

    try:
        for ev in guarded_ask_stream(question):
            if ev["type"] == "done":
                _save_answer(conversation_id, ev["answer"], ev["source"])
                ev["conversation_id"] = conversation_id
            yield line(ev)
    except Exception:
        logger.exception("stream failed")
        yield line({"type": "error",
                    "text": "Something went wrong while answering. Please try again."})


@app.post("/chat/stream")
def chat_stream(req: ChatRequest, _: None = Depends(rate_limit)):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    conversation_id = _save_user_message(redact_pii(question)[0], req.conversation_id)

    return StreamingResponse(
        _events(question, conversation_id),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
# Serve the frontend at http://localhost:8000/
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

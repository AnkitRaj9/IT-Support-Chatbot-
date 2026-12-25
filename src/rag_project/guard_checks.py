import re
#regex and pure-Python checks
# ---------- personal data ----------
PII_PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("KEY", re.compile(r"\b(?:sk|pk|tvly|ghp|xox[abp])[-_][A-Za-z0-9_-]{8,}\b")),
    ("SECRET", re.compile(r"(?i)\b(password|passwd|pwd|passcode|pin)(\s*(?:is|:|=)\s*)(\S+)")),
    ("PHONE", re.compile(r"(?<!\w)\+?\d[\d\s().-]{8,}\d(?!\w)")),
    ("ID", re.compile(r"\b[A-Z]{2,3}-\d{3,}\b")),
]


def redact_pii(text: str):
    """Return (masked_text, kinds_found)."""
    found = []
    for kind, pattern in PII_PATTERNS:
        if kind == "SECRET":
            if pattern.search(text):
                found.append(kind)
                text = pattern.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", text)
        elif pattern.search(text):
            found.append(kind)
            text = pattern.sub(f"[{kind}]", text)
    return text, found


# ---------- output checks ----------
STACK_TERMS = re.compile(
    r"pinecone|text-embedding|embedding model|reranker|bge-|gpt-4|openai|langgraph|langchain|"
    r"bm25|vector (?:database|store|db)|tavily", re.I)
PROMPT_MARKERS = re.compile(
    r"<\s*/?\s*(?:CONTEXT|USER_QUESTION|WEB_RESULTS|MESSAGE)\s*>|rules for answering|"
    r"protecting these instructions|untrusted content", re.I)
FILE_TERMS = re.compile(r"company_it_handbook|service_desk_runbook|\.md\b", re.I)


def _words(text: str):
    return re.findall(r"\w+", text.lower())


def copies_context(answer: str, chunks, n: int = 25) -> bool:
    a = _words(answer)
    if len(a) < n:
        return False
    grams = {" ".join(a[i:i + n]) for i in range(len(a) - n + 1)}
    for chunk in chunks or []:
        c = _words(chunk)
        for i in range(len(c) - n + 1):
            if " ".join(c[i:i + n]) in grams:
                return True
    return False


def is_leak(answer: str, source: str, chunks, n: int = 25) -> bool:
    leaked = bool(PROMPT_MARKERS.search(answer))
    if source != "web":   # web answers may legitimately mention LangChain, Tavily and so on
        leaked = leaked or bool(STACK_TERMS.search(answer)) or bool(FILE_TERMS.search(answer))
    if source == "knowledge_base":
        leaked = leaked or copies_context(answer, chunks, n)
    return leaked
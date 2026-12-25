from typing import List
from typing_extensions import TypedDict
from langchain_core.documents import Document


class AgentState(TypedDict):
    question: str          # the user's original question (never changed)
    current_query: str     # the query used for search (changes after a rewrite)
    route: str             # "direct" or "knowledge_base"
    scope: str             # "company" or "general" (decided only when the KB is weak)
    kb_docs: List[Document]
    kb_grade: str          # "good" or "weak"
    web_results: str
    web_grade: str         # "good" or "weak"
    context: List[str]     # the final evidence given to the generator (used by your eval)
    answer: str
    source_used: str       # "knowledge_base", "web", "direct" or "insufficient_evidence"
    retry_count: int
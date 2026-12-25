from langgraph.graph import StateGraph, START, END

from src.rag_project.state import AgentState
from src.rag_project import nodes as n


def build_graph():
    g = StateGraph(AgentState)

    # ---------- nodes ----------
    g.add_node("route_question", n.node_route)
    g.add_node("direct_answer", n.node_direct)
    g.add_node("retrieve_kb", n.node_retrieve_kb)
    g.add_node("grade_kb", n.node_grade_kb)
    g.add_node("generate_kb", n.node_generate_kb)
    g.add_node("check_scope", n.node_check_scope)
    g.add_node("not_covered", n.node_not_covered)
    g.add_node("search_web", n.node_search_web)
    g.add_node("grade_web", n.node_grade_web)
    g.add_node("generate_web", n.node_generate_web)
    g.add_node("rewrite_query", n.node_rewrite)
    g.add_node("insufficient", n.node_insufficient)

    # ---------- edges ----------
    g.add_edge(START, "route_question")

    g.add_conditional_edges(
        "route_question",
        n.decide_after_route,
        {"direct": "direct_answer", "retrieve_kb": "retrieve_kb"},
    )

    g.add_edge("retrieve_kb", "grade_kb")

    g.add_conditional_edges(
        "grade_kb",
        n.decide_after_kb_grade,
        {"generate_kb": "generate_kb", "check_scope": "check_scope"},
    )

    g.add_conditional_edges(
        "check_scope",
        n.decide_after_scope,
        {"search_web": "search_web", "not_covered": "not_covered"},
    )

    g.add_edge("search_web", "grade_web")

    g.add_conditional_edges(
        "grade_web",
        n.decide_after_web_grade,
        {
            "generate_web": "generate_web",
            "rewrite": "rewrite_query",
            "insufficient": "insufficient",
        },
    )

    g.add_edge("rewrite_query", "search_web")

    # every answer ends the run
    for end_node in ["direct_answer", "generate_kb", "not_covered", "generate_web", "insufficient"]:
        g.add_edge(end_node, END)

    return g.compile()


app = build_graph()


def ask(question: str, verbose: bool = False) -> dict:
    """Run the workflow. Returns query, context, answer, source (same shape as your RagPipeline,
    plus the source type)."""
    state: AgentState = {
        "question": question, "current_query": question, "route": "", "scope": "",
        "kb_docs": [], "kb_grade": "", "web_results": "", "web_grade": "",
        "context": [], "answer": "", "source_used": "", "retry_count": 0,
    }

    path = []
    for update in app.stream(state, stream_mode="updates"):
        for node_name, changes in update.items():
            path.append(node_name)
            state.update(changes)

    if verbose:
        print("PATH:", " -> ".join(path))

    return {
        "query": question,
        "context": state["context"],
        "answer": state["answer"],
        "source": state["source_used"],
        "path": path,
    }
ANSWER_NODES = {"direct_answer", "generate_kb", "generate_web"}
FIXED_NODES = {"not_covered", "insufficient"}


def ask_stream(question: str):
    state = {
        "question": question, "current_query": question, "route": "", "scope": "",
        "kb_docs": [], "kb_grade": "", "web_results": "", "web_grade": "",
        "context": [], "answer": "", "source_used": "", "retry_count": 0,
    }

    path = []
    streamed = False

    for mode, payload in app.stream(state, stream_mode=["messages", "updates"]):
        if mode == "messages":
            chunk, meta = payload
            if meta.get("langgraph_node") in ANSWER_NODES and chunk.content:
                streamed = True
                yield {"type": "token", "text": chunk.content}
        else:
            for node, changes in payload.items():
                path.append(node)
                state.update(changes)
                if node in FIXED_NODES:
                    yield {"type": "token", "text": changes["answer"]}
                elif node in ANSWER_NODES and not streamed:
                    yield {"type": "token", "text": changes["answer"]}

    yield {
        "type": "done",
        "answer": state["answer"],
        "source": state["source_used"],
        "path": path,
        "context": state["context"],
    }

# test: python -m src.rag_project.workflow
if __name__ == "__main__":
    tests = [
        ("KB answer", "my vpn is not connecting, what should i try?"),
        ("Not covered", "How long does my account stay locked?"),
        ("Web fallback", "What is the current LangChain Tavily package for Python?"),
        ("Direct", "hello, how are you?"),
    ]
    for label, q in tests:
        r = ask(q)
        print("=" * 80)
        print(f"TEST   : {label}")
        print(f"QUESTION: {q}")
        print(f"PATH   : {' -> '.join(r['path'])}")
        print(f"SOURCE : {r['source']}")
        print(f"ANSWER :\n{r['answer']}")
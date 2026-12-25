from dotenv import load_dotenv
from langchain_tavily import TavilySearch

load_dotenv()  # loads TAVILY_API_KEY from .env

_search = TavilySearch(
    max_results=5,
    topic="general",
    include_answer=True,
    include_raw_content=False,
)


def search_web(query: str) -> str:
    """Search the web with Tavily and return the results as one text block.
    Returns an empty string if the search fails or finds nothing."""
    try:
        result = _search.invoke({"query": query})
    except Exception as e:
        print(f"[web_search] failed: {e}")
        return ""

    # Tavily returns a dict in current versions; handle other shapes safely.
    if not isinstance(result, dict):
        return str(result) if result else ""

    lines = []

    answer = result.get("answer")
    if answer:
        lines.append(f"Tavily summary: {answer}")

    for item in result.get("results", []):
        title = item.get("title", "")
        url = item.get("url", "")
        content = item.get("content", "")
        lines.append(f"Title: {title}\nURL: {url}\nContent: {content}")

    return "\n\n".join(lines)


# test: python -m src.rag_project.web_search
if __name__ == "__main__":
    text = search_web("What is the current LangChain Tavily package for Python?")
    print("Characters returned:", len(text))
    print()
    print(text[:800])
from langsmith import traceable

from src.rag_project.hybrid_reranker import build_hybrid_retriever
from src.rag_project.generator import generate

class RagPipeline:
    def __init__(self, fetch_k=10, top_k=5):
        # built once: connects to Pinecone and builds the BM25 index
        self.retriever = build_hybrid_retriever(
            use_rerank=True, fetch_k=fetch_k, top_k=top_k
        )

    @traceable(run_type="chain", name="RagPipeline")
    def invoke(self, query: str) -> dict:
        # 1. RETRIEVE: hybrid search, then rerank down to top_k documents
        docs = self.retriever.invoke(query)

        # 2. UNPACK: the generator wants list[str]
        context = [doc.page_content for doc in docs]

        # 3. GENERATE: grounded answer from the retrieved context
        answer = generate(query, context)

        return {
            "query": query,
            "context": context,
            "answer": answer,
        }


# smoke test: python -m src.rag_project.pipeline
if __name__ == "__main__":
    rag = RagPipeline()
    result = rag.invoke("my vpn is not connecting, what should i try?")
    print("QUERY:  ", result["query"])
    print("ANSWER: ", result["answer"])
    print("\nCONTEXT CHUNKS:")
    for i, chunk in enumerate(result["context"]):
        print(f"  [{i}] {chunk[:120]}...")
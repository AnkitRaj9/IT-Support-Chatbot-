import os

from dotenv import load_dotenv
from langchain_community.retrievers import BM25Retriever
from pinecone import Pinecone

from src.rag_project.retriver import load_store, get_chunks, FETCH_K, FINAL_K

load_dotenv()


def reciprocal_rank_fusion(result_lists, c=60):
    """Merge ranked lists. A chunk ranked high in either list scores high."""
    scores, docs = {}, {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            key = doc.page_content
            docs[key] = doc
            scores[key] = scores.get(key, 0) + 1 / (c + rank + 1)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [docs[key] for key in ordered]


class HybridRerankRetriever:
    def __init__(self, use_rerank=True, fetch_k=FETCH_K, top_k=FINAL_K):
        self.use_rerank = use_rerank
        self.fetch_k = fetch_k
        self.top_k = top_k

        # vector side (Pinecone)
        self.vector = load_store().as_retriever(search_kwargs={"k": fetch_k})

        # keyword side (BM25, built in memory from the same chunks)
        self.bm25 = BM25Retriever.from_documents(get_chunks())
        self.bm25.k = fetch_k

        # reranker client (hosted by Pinecone)
        self.pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    def invoke(self, query):
        vector_docs = self.vector.invoke(query)
        keyword_docs = self.bm25.invoke(query)

        candidates = reciprocal_rank_fusion([vector_docs, keyword_docs])

        if not self.use_rerank:
            return candidates[: self.top_k]

        result = self.pc.inference.rerank(
            model="bge-reranker-v2-m3",
            query=query,
            documents=[d.page_content for d in candidates],
            top_n=min(self.top_k, len(candidates)),
            return_documents=False,
        )
        return [candidates[r.index] for r in result.data]


def build_hybrid_retriever(use_rerank=True, fetch_k=FETCH_K, top_k=FINAL_K):
    return HybridRerankRetriever(use_rerank=use_rerank, fetch_k=fetch_k, top_k=top_k)
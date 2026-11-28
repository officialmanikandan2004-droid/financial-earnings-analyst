import logging
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.vector_retriever import VectorRetriever

logger = logging.getLogger(__name__)
RRF_K = 60

class HybridRetriever:
    def __init__(self, bm25=None, vector=None):
        self.bm25 = bm25 or BM25Retriever()
        self.vector = vector or VectorRetriever()

    def _rrf(self, bm25_ids, vec_ids):
        scores = {}
        for rank, d in enumerate(bm25_ids): scores[d] = scores.get(d,0.0) + 1.0/(RRF_K+rank+1)
        for rank, d in enumerate(vec_ids):  scores[d] = scores.get(d,0.0) + 1.0/(RRF_K+rank+1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def retrieve(self, query, top_k=5, ticker_filter=None, fiscal_period_filter=None):
        bm25_ids = self.bm25.get_scores_for_rrf(query, ticker_filter=ticker_filter)[:50]
        vec_ids  = self.vector.get_ranked_ids_for_rrf(query, top_k=50, ticker_filter=ticker_filter, fiscal_period_filter=fiscal_period_filter)
        fused    = self._rrf(bm25_ids, vec_ids)
        bm25_rank = {d:r for r,d in enumerate(bm25_ids,1)}
        vec_rank  = {d:r for r,d in enumerate(vec_ids,1)}
        results = []
        for final_rank, (doc_id, rrf_score) in enumerate(fused[:top_k], 1):
            chunk = self.bm25.get_by_id(doc_id) or {}
            results.append({"doc_id": doc_id, "rrf_score": round(rrf_score,6), "bm25_rank": bm25_rank.get(doc_id,999), "vector_rank": vec_rank.get(doc_id,999), "final_rank": final_rank, "text": chunk.get("text",""), "metadata": chunk.get("metadata",{})})
        return results

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    bm25 = BM25Retriever()
    bm25.load()
    h = HybridRetriever(bm25=bm25, vector=VectorRetriever())
    hits = h.retrieve("Apple total revenue fiscal year 2024", top_k=5, ticker_filter="AAPL")
    print(f"Test 1 AAPL tickers: {set(x['metadata'].get('ticker') for x in hits)}")
    hits2 = h.retrieve("Microsoft total revenue fiscal year 2024", top_k=3, ticker_filter="MSFT")
    print(f"Test 2 MSFT tickers: {set(x['metadata'].get('ticker') for x in hits2)}")
    hits3 = h.retrieve("Apple net sales total fiscal 2024", top_k=10, ticker_filter="AAPL")
    print(f"Test 3 $391,035 found: {any('391,035' in x['text'] for x in hits3)}")
    print("Done!")

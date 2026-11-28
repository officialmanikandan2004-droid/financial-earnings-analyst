"""
vector_retriever.py — Dense semantic search via Qdrant + nomic-embed-text.
ticker_filter supported via Qdrant payload filtering.
"""
import logging
from typing import Optional
import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

logger = logging.getLogger(__name__)

COLLECTION = "sec_filings"
EMBED_MODEL = "nomic-embed-text"


class VectorRetriever:
    def __init__(self, qdrant_url="http://localhost:6333"):
        self.client = QdrantClient(url=qdrant_url)
        logger.info(f"VectorRetriever connected to Qdrant")

    def embed(self, text: str) -> list[float]:
        return ollama.embeddings(model=EMBED_MODEL, prompt=text)["embedding"]

    def _filter(self, ticker: str = None, fiscal_period: str = None):
        conditions = []
        if ticker:
            conditions.append(FieldCondition(key="ticker", match=MatchValue(value=ticker.upper())))
        if fiscal_period:
            conditions.append(FieldCondition(key="fiscal_period", match=MatchValue(value=fiscal_period)))
        return Filter(must=conditions) if conditions else None

    def retrieve(self, query: str, top_k: int = 10,
                 ticker_filter: str = None,
                 fiscal_period_filter: str = None) -> list[dict]:
        vec    = self.embed(query)
        result = self.client.query_points(
            collection_name=COLLECTION,
            query=vec,
            limit=top_k,
            query_filter=self._filter(ticker_filter, fiscal_period_filter),
        )
        results = []
        for rank, hit in enumerate(result.points, 1):
            payload = hit.payload or {}
            results.append({
                "doc_id":   str(hit.id),
                "score":    float(hit.score),
                "text":     payload.get("text", ""),
                "metadata": {k: v for k, v in payload.items() if k != "text"},
                "rank":     rank,
            })
        return results

    def get_ranked_ids_for_rrf(self, query: str, top_k: int = 50,
                               ticker_filter: str = None,
                               fiscal_period_filter: str = None) -> list[str]:
        return [r["doc_id"] for r in self.retrieve(
            query, top_k=top_k,
            ticker_filter=ticker_filter,
            fiscal_period_filter=fiscal_period_filter,
        )]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    r = VectorRetriever()

    print("Test 1 — AAPL revenue (semantic)")
    hits = r.retrieve("Apple total revenue fiscal year 2024", top_k=5, ticker_filter="AAPL")
    for h in hits:
        print(f"  [{h['rank']}] {h['metadata'].get('ticker')} | {h['text'][:80]}")

    print("\nTest 2 — MSFT revenue")
    hits = r.retrieve("Microsoft total revenue fiscal year 2024", top_k=3, ticker_filter="MSFT")
    for h in hits:
        print(f"  [{h['rank']}] {h['metadata'].get('ticker')} | {h['text'][:80]}")

    print("\nTest 3 — cross-company contamination check")
    hits = r.retrieve("total revenue fiscal year 2024", top_k=5, ticker_filter="AAPL")
    tickers = {h["metadata"].get("ticker") for h in hits}
    print(f"  Tickers in AAPL-filtered results: {tickers} (should be only AAPL)")

    found = any("391,035" in h["text"] for h in r.retrieve("Apple net sales total", top_k=50, ticker_filter="AAPL"))
    print(f"\n$391,035 reachable via vector search: {found}")

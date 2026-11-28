import json, logging
from pathlib import Path
from typing import Optional
import numpy as np
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

class BM25Retriever:
    def __init__(self, index_path="data/cache/bm25_index.json"):
        self.bm25 = None
        self.corpus = []
        self.doc_ids = []
        self.metadata = []
        self.index_path = Path(index_path)

    def build_index(self, corpus, doc_ids, metadata=None):
        self.corpus = corpus
        self.doc_ids = doc_ids
        self.metadata = metadata or [{} for _ in corpus]
        self.bm25 = BM25Okapi([t.lower().split() for t in corpus])
        logger.info(f"BM25 built over {len(corpus)} chunks")

    def get_scores_for_rrf(self, query, ticker_filter=None):
        scores = self.bm25.get_scores(query.lower().split())
        indices = np.argsort(scores)[::-1]
        result = []
        for i in indices:
            if ticker_filter and self.metadata[i].get("ticker","").upper() != ticker_filter.upper():
                continue
            result.append(self.doc_ids[i])
        return result

    def retrieve(self, query, top_k=10, ticker_filter=None):
        scores = self.bm25.get_scores(query.lower().split())
        indices = np.argsort(scores)[::-1]
        results = []
        for i in indices:
            if len(results) >= top_k: break
            if ticker_filter and self.metadata[i].get("ticker","").upper() != ticker_filter.upper(): continue
            if scores[i] == 0.0: continue
            results.append({"doc_id": self.doc_ids[i], "score": float(scores[i]), "text": self.corpus[i], "metadata": self.metadata[i], "rank": len(results)+1})
        return results

    def get_by_id(self, doc_id):
        if doc_id not in self.doc_ids: return None
        i = self.doc_ids.index(doc_id)
        return {"text": self.corpus[i], "metadata": self.metadata[i]}

    def save(self):
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps({"corpus": self.corpus, "doc_ids": self.doc_ids, "metadata": self.metadata}, ensure_ascii=False), encoding="utf-8")
        logger.info(f"Saved → {self.index_path}")

    def load(self):
        if not self.index_path.exists(): return False
        d = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.build_index(d["corpus"], d["doc_ids"], d["metadata"])
        return True

    def stats(self):
        return {"chunks": len(self.corpus), "tickers": sorted({m.get("ticker","?") for m in self.metadata})}

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    corpus, doc_ids, metadata = [], [], []
    gid = 0
    for ticker in ["AAPL","MSFT","TSLA"]:
        chunks = json.loads(Path(f"data/embeddings/{ticker}_embeddings.json").read_text(encoding="utf-8"))
        for c in chunks:
            if not c.get("text"): continue
            corpus.append(c["text"]); doc_ids.append(str(gid))
            metadata.append({"ticker": c.get("ticker",ticker), "fiscal_period": c.get("fiscal_period",""), "filing_type": c.get("filing_type","10-K"), "type": c.get("type","text")})
            gid += 1
    r = BM25Retriever()
    r.build_index(corpus, doc_ids, metadata)
    r.save()
    print(r.stats())
    a = [r.metadata[r.doc_ids.index(d)]["ticker"] for d in r.get_scores_for_rrf("Apple revenue", ticker_filter="AAPL")[:20]]
    m = [r.metadata[r.doc_ids.index(d)]["ticker"] for d in r.get_scores_for_rrf("Microsoft revenue", ticker_filter="MSFT")[:20]]
    print(f"AAPL top-20 tickers: {set(a)}")
    print(f"MSFT top-20 tickers: {set(m)}")
    found = any("391,035" in h["text"] for h in r.retrieve("Apple net sales", top_k=50, ticker_filter="AAPL"))
    print(f"$391,035 reachable via BM25: {found}")

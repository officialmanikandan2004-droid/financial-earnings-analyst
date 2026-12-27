import os, sys, collections
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")
from qdrant_client import QdrantClient
from src.retrieval.bm25_retriever import BM25Retriever

b = BM25Retriever()
if not b.load():
    sys.exit("BM25 index not found")
client = QdrantClient(url="http://localhost:6333")
n_q = client.get_collection("sec_filings").points_count
print("BM25 chunks:", len(b.corpus), "| Qdrant points:", n_q, "| same count:", len(b.corpus) == n_q)

ids = list(range(0, n_q, 25))
pts = client.retrieve(collection_name="sec_filings", ids=ids, with_payload=True)
mism = 0
for pt in pts:
    bm = b.get_by_id(str(pt.id))
    q_text = (pt.payload or {}).get("text", "")
    if bm is None or bm["text"][:2000] != q_text:
        mism += 1
        if mism <= 3:
            print("MISMATCH at id", pt.id)
print("id alignment: checked", len(pts), "points, mismatches:", mism)

print("fiscal_period labels in the corpus (ticker, label): count")
c = collections.Counter((m.get("ticker"), m.get("fiscal_period")) for m in b.metadata)
for k, v in sorted(c.items(), key=lambda kv: str(kv[0])):
    print("  ", k, v)

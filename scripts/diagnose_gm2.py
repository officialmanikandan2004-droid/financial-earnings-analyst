import os, sys
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")
from src.pipeline import crag_pipeline as cp

def txt(c):
    return str(c["text"]) if isinstance(c, dict) and "text" in c else str(c)

p = cp.CRAGPipeline()
chunks = p.hybrid.retrieve(query="gross margin", top_k=50, ticker_filter="MSFT")
print("chunks:", len(chunks))
for n in (10, 20, 21, 25, 30, 50):
    print("n =", n, "->", cp._direct_value_key(chunks, "gross margin", 2, n=n))
for r in (13, 20, 24):
    if r < len(chunks):
        t = txt(chunks[r])
        i = t.lower().find("gross margin")
        print("rank", r, "|", t[max(0, i - 60): i + 160].replace("\n", " "))
print("ranks containing 146,052:", [r for r, c in enumerate(chunks) if "146,052" in txt(c)])

import os, re, sys, json
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")
from src.pipeline import crag_pipeline as cp

def txt(c):
    return str(c["text"]) if isinstance(c, dict) and "text" in c else str(c)

p = cp.CRAGPipeline()
chunks = p.hybrid.retrieve(query="gross margin", top_k=200, ticker_filter="MSFT")
print("retrieved:", len(chunks))
hits = [(r, c) for r, c in enumerate(chunks) if "146,052" in txt(c)]
print("ranks of chunks containing 146,052 (top 200):", [r for r, _ in hits])
for r, c in hits[:3]:
    t = txt(c)
    i = t.find("146,052")
    print("rank", r, "|", t[max(0, i - 200): i + 120].replace("\n", " "))
rows = [r for r, c in enumerate(chunks) if re.search(r"gross margin\s*\$?\s*[\d,]{5,}", txt(c).lower())]
print("ranks with a 'gross margin <number>' pattern:", rows[:10])

path = os.path.join("data", "embeddings", "MSFT_embeddings.json")
data = json.load(open(path, encoding="utf-8"))
items = data if isinstance(data, list) else next((v for v in data.values() if isinstance(v, list)), [])
found = [x for x in items if "146,052" in txt(x)]
print("corpus chunks containing 146,052:", len(found))
for x in found[:3]:
    t = txt(x)
    i = t.find("146,052")
    print("  corpus |", t[max(0, i - 200): i + 120].replace("\n", " "))

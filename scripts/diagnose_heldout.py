import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pipeline.crag_pipeline import CRAGPipeline, _metric_query
from heldout_benchmark import QA

p = CRAGPipeline()

def fmt(v):
    return f"{v:,}" if isinstance(v, int) else str(v)

ok = total = 0
for i, (t, q, truth) in enumerate(QA, 1):
    if truth is None:
        continue
    total += 1
    sq = _metric_query(q)
    ch = p.hybrid.retrieve(query=sq, top_k=20, ticker_filter=t)
    ch = [c for c in ch if "pro forma" not in c.get("text", "").lower()]
    ch = sorted(ch, key=lambda c: 0 if sq in c.get("text", "").lower() else 1)
    ranks = [k for k, c in enumerate(ch, 1) if fmt(truth) in c.get("text", "")]
    if ranks and ranks[0] <= 10:
        ok += 1
        where = f"IN CONTEXT (rank {ranks[0]})"
    elif ranks:
        where = f"rank {ranks[0]}, beyond context"
    else:
        where = "NOT RETRIEVED"
    print(f"#{i:02d} {where:28s} {q[:58]}")
print(f"\nCorrect number reaches the model: {ok}/{total}")

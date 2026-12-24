import os, re, sys
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")
from src.pipeline import crag_pipeline as cp

CASES = [
    ("MSFT", "What was Microsoft gross margin in fiscal year 2023?"),
    ("MSFT", "What was Microsoft's EPS in fiscal 2025?"),
    ("AAPL", "What was Apple's R&D spending in fiscal 2025?"),
    ("AAPL", "What did Apple spend on research and development in 2025?"),
    ("TSLA", "How much revenue did Tesla make in 2024?"),
    ("AAPL", "Apple's SG&A for fiscal 2025?"),
    ("AAPL", "What was Apple research and development expense in fiscal year 2025?"),
]

def txt(c):
    if isinstance(c, dict):
        for k in ("text", "content", "chunk_text", "page_content"):
            if k in c:
                return str(c[k])
        return str(c)
    return str(c)

p = cp.CRAGPipeline()
first = True
for t, q in CASES:
    print("=" * 78)
    print(t, "|", q)
    sq = cp._metric_query(q)
    ck = cp._core_key(sq)
    cands = cp._key_candidates(sq)
    if isinstance(cands, str):
        cands = [cands]
    m = re.search(r"(20\d\d)", q)
    year = int(m.group(1)) if m else None
    idx = cp.LATEST_FY[t] - year if year else None
    print("cleaned query :", repr(sq))
    print("core key      :", repr(ck))
    print("candidates    :", list(cands))
    print("year, idx     :", year, idx)
    chunks = p.hybrid.retrieve(query=sq, top_k=50, ticker_filter=t)
    if first:
        c0 = chunks[0]
        print("chunk type    :", type(c0).__name__, list(c0.keys()) if isinstance(c0, dict) else "")
        first = False
    scan = chunks
    if "pro forma" not in q.lower():
        scan = [c for c in chunks if "pro forma" not in txt(c).lower()]
    print("chunks        :", len(chunks), "| after pro-forma filter:", len(scan))
    print("metric present:", cp._metric_present(scan, ck))
    if idx is not None and 0 <= idx <= 2:
        for key in cands:
            try:
                v = cp._direct_value_key(scan, key, idx)
            except Exception as e:
                v = "ERR " + repr(e)
            print("  key", repr(key), "->", v)
        print("direct value  :", cp._direct_value(scan, sq, idx))
    else:
        print("direct value  : (year outside window, skipped)")
    needle = (ck or sq).lower()
    shown = 0
    for rank, c in enumerate(scan):
        low = txt(c).lower()
        i = low.find(needle)
        if i >= 0 and shown < 4:
            snippet = txt(c)[i:i + 150].replace("\n", " ")
            print("  row@rank", rank, ":", snippet)
            shown += 1
    if shown == 0:
        print("  (phrase", repr(needle), "not found in any retrieved chunk)")
    r = p.run(q, t)
    print("FINAL ANSWER  :", r["answer_text"])

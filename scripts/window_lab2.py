import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pipeline.crag_pipeline import CRAGPipeline, _metric_query, _window, _core_key
from heldout_benchmark import QA

NUM = re.compile(r"\d[\d,]*\.?\d*")

def fmt(v):
    return f"{v:,}" if isinstance(v, int) else str(v)

DEV = [
    ("AAPL", "What was Apple total net sales in fiscal year 2024?", 391035),
    ("MSFT", "What was Microsoft total revenue in fiscal year 2025?", 281724),
    ("AAPL", "What was Apple iPhone net sales in fiscal year 2024?", 201183),
    ("AAPL", "What was Apple gross margin in fiscal year 2024?", 180683),
    ("AAPL", "What was Apple Mac net sales in fiscal year 2024?", 29984),
    ("MSFT", "What was Microsoft net income in fiscal year 2025?", 101832),
    ("TSLA", "What was Tesla automotive sales revenue in fiscal year 2025?", 65821),
    ("MSFT", "What was Microsoft gross margin in fiscal year 2025?", 193893),
    ("AAPL", "What was Apple Services net sales in fiscal year 2024?", 96169),
    ("MSFT", "What was Microsoft operating income in fiscal year 2025?", 128528),
]

CASES = []
for i, (t, q, v) in enumerate(QA, 1):
    if v is not None:
        CASES.append((f"H{i:02d} {t}", t, q, fmt(v)))
for i, (t, q, v) in enumerate(DEV, 1):
    CASES.append((f"D{i:02d} {t}", t, q, fmt(v)))

def strict_rows(chunks, sq, n):
    key = _core_key(sq)
    words = key.split()
    if not words:
        return []
    body = r"\W+".join(re.escape(w) for w in words)
    pat = re.compile(r"(?<![A-Za-z])" + body + r"[ \t\r\n|:$(]*(\d[\d,]*\.?\d*)", re.I)
    rows, seen = [], set()
    for c in chunks[:n]:
        text = c.get("text", "")
        for m in pat.finditer(text):
            tail = text[m.start(1): m.start(1) + 90]
            nums = [x for x in NUM.findall(tail) if len(re.sub(r"\D", "", x)) >= 2]
            if len(nums) < 2:
                continue
            sig = tuple(x.replace(",", "") for x in nums[:3])
            if sig in seen:
                continue
            seen.add(sig)
            first = float(nums[0].replace(",", "").rstrip("."))
            rows.append((first, text[max(0, m.start() - 40): m.start() + 260].strip()))
    rows.sort(key=lambda r: -r[0])
    return [{"text": s} for _, s in rows[:5]]

def merged(ch_sorted, ch_scan, sq, n):
    out = list(strict_rows(ch_scan, sq, n))
    seen = {r["text"] for r in out}
    for w in _window(ch_sorted, sq):
        if len(out) >= 8:
            break
        if w["text"] not in seen:
            out.append(w)
            seen.add(w["text"])
    return out

def pos(wins, s):
    for i, w in enumerate(wins, 1):
        if s in w["text"]:
            return i
    return None

p = CRAGPipeline()
names = ["A", "C8", "C20", "C50"]
tally = {k: [0, 0] for k in names}
print(f"{'case':14s} " + " ".join(f"{k:>5s}" for k in names) + "   (position of the CORRECT figure in what the model would see)")
still_missing = []
for label, t, q, truth in CASES:
    sq = _metric_query(q)
    ch50 = p.hybrid.retrieve(query=sq, top_k=50, ticker_filter=t)
    ch50 = [c for c in ch50 if "pro forma" not in c.get("text", "").lower()]
    ch20 = ch50[:20]
    ch_sorted = sorted(ch20, key=lambda c: 0 if sq in c.get("text", "").lower() else 1)
    res = {
        "A": _window(ch_sorted, sq),
        "C8": merged(ch_sorted, ch50, sq, 8),
        "C20": merged(ch_sorted, ch50, sq, 20),
        "C50": merged(ch_sorted, ch50, sq, 50),
    }
    cells = []
    for k in names:
        ps = pos(res[k], truth)
        cells.append(str(ps) if ps else "NO")
        if ps:
            tally[k][0] += 1
            if ps <= 3:
                tally[k][1] += 1
    if cells[3] == "NO":
        still_missing.append(f"{label}: {truth}")
    print(f"{label:14s} " + " ".join(f"{c:>5s}" for c in cells))

print(f"\nOut of {len(CASES)} cases:   figure present / in top 3")
for k in names:
    print(f"  {k:4s} {tally[k][0]:3d} / {tally[k][1]:3d}")
print("\nStill missing with C50:", still_missing or "none")

import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pipeline.crag_pipeline import CRAGPipeline, _metric_query, _core_key, LATEST_FY
from heldout_benchmark import QA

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
        CASES.append((f"H{i:02d} {t}", t, q, float(v)))
for i, (t, q, v) in enumerate(DEV, 1):
    CASES.append((f"D{i:02d} {t}", t, q, float(v)))

NUMTOK = re.compile(r"[ \t\r\n|$(]*(\d[\d,]*\.?\d*)[ \t]*\)?[ \t]*(%?)")

def parse_row(text, start):
    vals, i = [], start
    while len(vals) < 4:
        m = NUMTOK.match(text, i)
        if not m or m.group(2) == "%":
            break
        raw = m.group(1).rstrip(".,")
        try:
            vals.append(float(raw.replace(",", "")))
        except ValueError:
            break
        i = m.end()
    return vals

def find_rows(chunks, sq, n=20):
    words = _core_key(sq).split()
    if not words:
        return []
    body = r"\W+".join(re.escape(w) for w in words)
    pat = re.compile(r"(?<![A-Za-z])" + body + r"[ \t\r\n|:$(]*(?=\d)", re.I)
    rows = []
    for rank, c in enumerate(chunks[:n]):
        text = c.get("text", "")
        for m in pat.finditer(text):
            vals = parse_row(text, m.end())
            if len(vals) >= 2:
                rows.append({"rank": rank, "vals": vals})
    return rows

def choose(rows, idx, mode):
    ok = [r for r in rows if len(r["vals"]) > idx]
    if not ok:
        return None
    if mode == "S1":
        ok.sort(key=lambda r: (-r["vals"][0], r["rank"]))
        return ok[0]["vals"][idx]
    groups = {}
    for r in ok:
        v = r["vals"][idx]
        g = groups.setdefault(v, {"n": 0, "rank": r["rank"]})
        g["n"] += 1
        g["rank"] = min(g["rank"], r["rank"])
    if mode == "S2":
        best = sorted(groups.items(), key=lambda kv: (-kv[1]["n"], kv[1]["rank"]))[0]
    else:
        best = sorted(groups.items(), key=lambda kv: (-kv[1]["n"], -kv[0]))[0]
    return best[0]

def same(a, b):
    return a is not None and abs(a - b) <= 1e-6 * max(1.0, abs(b))

p = CRAGPipeline()
modes = ["S1", "S2", "S3"]
score = {m: 0 for m in modes}
bad = []
print(f"{'case':10s} {'rows':>4s}  " + "  ".join(f"{m:>14s}" for m in modes))
for label, t, q, truth in CASES:
    sq = _metric_query(q)
    ch = p.hybrid.retrieve(query=sq, top_k=50, ticker_filter=t)
    ch = [c for c in ch if "pro forma" not in c.get("text", "").lower()]
    year = int(re.search(r"20\d{2}", q).group(0))
    idx = LATEST_FY[t] - year
    rows = find_rows(ch, sq, 20)
    cells = []
    for m in modes:
        v = choose(rows, idx, m)
        if same(v, truth):
            score[m] += 1
            cells.append("ok")
        else:
            cells.append("WRONG " + ("none" if v is None else f"{v:,.2f}"))
            bad.append(f"{label} {m}: got {v} want {truth:,.2f}")
    print(f"{label:10s} {len(rows):4d}  " + "  ".join(f"{c:>14s}" for c in cells))
print(f"\nOut of {len(CASES)}:  " + "   ".join(f"{m}={score[m]}" for m in modes))
print("\nMisses:")
for b in bad:
    print(" ", b)

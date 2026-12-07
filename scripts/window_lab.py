import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pipeline.crag_pipeline import CRAGPipeline, _metric_query, _window, _core_key

NUM = re.compile(r"\d[\d,]*\.?\d*")

def window_b(chunks, sq, n=8):
    key = _core_key(sq)
    words = key.split()
    if not words:
        return []
    pat = re.compile(r"\W+".join(re.escape(w) for w in words), re.I)
    rows, seen = [], set()
    for c in chunks[:n]:
        text = c.get("text", "")
        for m in pat.finditer(text):
            tail = text[m.end(): m.end() + 90]
            nums = [x for x in NUM.findall(tail) if len(re.sub(r"\D", "", x)) >= 2]
            if len(nums) < 2:
                continue
            snip = text[max(0, m.start() - 40): m.start() + 260].strip()
            if snip in seen:
                continue
            seen.add(snip)
            rows.append((float(nums[0].replace(",", "")), snip))
    rows.sort(key=lambda r: -r[0])
    return [{"text": s} for _, s in rows[:6]]

def pos(wins, s):
    for i, w in enumerate(wins, 1):
        if s in w["text"]:
            return i
    return None

CASES = [
    ("H15 MSFT R&D FY25", "MSFT", "What was Microsoft research and development expense in fiscal year 2025?", "32,488", "3.0"),
    ("H19 MSFT pretax FY25", "MSFT", "What was Microsoft income before income taxes in fiscal year 2025?", "123,627", "69,212"),
    ("H20 MSFT tax prov FY25", "MSFT", "What was Microsoft provision for income taxes in fiscal year 2025?", "21,795", "28,851"),
    ("H22 MSFT op inc FY24", "MSFT", "What was Microsoft operating income in fiscal year 2024?", "109,433", "59,661"),
    ("H24 MSFT gross mgn FY24", "MSFT", "What was Microsoft gross margin in fiscal year 2024?", "171,008", "8.2"),
    ("D4 AAPL gross margin", "AAPL", "What was Apple gross margin in fiscal year 2024?", "180,683", "109,633"),
    ("D7 TSLA automotive", "TSLA", "What was Tesla automotive sales revenue in fiscal year 2025?", "65,821", "6,660"),
    ("D8 MSFT gross mgn FY25", "MSFT", "What was Microsoft gross margin in fiscal year 2025?", "193,893", "3,500"),
    ("ok AAPL net sales", "AAPL", "What was Apple total net sales in fiscal year 2024?", "391,035", None),
    ("ok MSFT op inc FY25", "MSFT", "What was Microsoft operating income in fiscal year 2025?", "128,528", None),
    ("ok MSFT net inc FY25", "MSFT", "What was Microsoft net income in fiscal year 2025?", "101,832", None),
    ("ok AAPL services", "AAPL", "What was Apple Services net sales in fiscal year 2024?", "96,169", None),
    ("ok AAPL net income", "AAPL", "What was Apple net income in fiscal year 2024?", "93,736", None),
    ("ok AAPL assets", "AAPL", "What were Apple total assets in fiscal year 2024?", "364,980", None),
    ("ok MSFT rev FY24", "MSFT", "What was Microsoft total revenue in fiscal year 2024?", "245,122", None),
    ("ok AAPL R&D", "AAPL", "What was Apple research and development expense in fiscal year 2024?", "31,370", None),
    ("ok MSFT S&M FY25", "MSFT", "What was Microsoft sales and marketing expense in fiscal year 2025?", "25,654", None),
]

p = CRAGPipeline()
print(f"{'case':26s} {'A: now':>8s} {'B: rows':>8s}   (window number where the CORRECT figure sits; NO = missing)")
detail = []
a_ok = b_ok = 0
for label, t, q, truth, wrong in CASES:
    sq = _metric_query(q)
    ch = p.hybrid.retrieve(query=sq, top_k=20, ticker_filter=t)
    ch = [c for c in ch if "pro forma" not in c.get("text", "").lower()]
    ch = sorted(ch, key=lambda c: 0 if sq in c.get("text", "").lower() else 1)
    wa, wb = _window(ch, sq), window_b(ch, sq)
    pa, pb = pos(wa, truth), pos(wb, truth)
    a_ok += pa is not None
    b_ok += (pb is not None and pb <= 3)
    print(f"{label:26s} {str(pa or 'NO'):>8s} {str(pb or 'NO'):>8s}")
    if wrong:
        w_i = pos(wa, wrong)
        if w_i:
            t_ = wa[w_i - 1]["text"]
            j = t_.find(wrong)
            detail.append(f"{label}: wrong '{wrong}' is in window {w_i}: ..." + t_[max(0, j - 110): j + 50].replace("\n", " ") + "...")
        else:
            detail.append(f"{label}: wrong '{wrong}' is NOT in any window")
print(f"\nCorrect figure present in A windows: {a_ok}/{len(CASES)}   in B top-3: {b_ok}/{len(CASES)}")
print("\nWhere the wrong numbers come from:")
for d in detail:
    print(" ", d)

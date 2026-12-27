import sys, re, json, logging
from pathlib import Path
from datetime import datetime
from collections import Counter
sys.path.append(str(Path(__file__).parent.parent))
logging.basicConfig(level=logging.WARNING)
from src.pipeline.crag_pipeline import CRAGPipeline

QA_PAIRS = [
    {"q": "What was Apple total net sales in fiscal year 2024?",          "ticker": "AAPL", "gt": 391035, "label": "$391.0B"},
    {"q": "What was Microsoft total revenue in fiscal year 2025?",        "ticker": "MSFT", "gt": 281724, "label": "$281.7B"},
    {"q": "What was Apple iPhone net sales in fiscal year 2024?",         "ticker": "AAPL", "gt": 201183, "label": "$201.2B"},
    {"q": "What was Apple gross margin in fiscal year 2024?",             "ticker": "AAPL", "gt": 180683, "label": "$180.7B"},
    {"q": "What was Apple Mac net sales in fiscal year 2024?",            "ticker": "AAPL", "gt": 29984,  "label": "$30.0B"},
    {"q": "What was Microsoft net income in fiscal year 2025?",           "ticker": "MSFT", "gt": 101832, "label": "$101.8B"},
    {"q": "What was Tesla automotive sales revenue in fiscal year 2025?", "ticker": "TSLA", "gt": 65821,  "label": "$65.8B"},
    {"q": "What was Microsoft gross margin in fiscal year 2025?",         "ticker": "MSFT", "gt": 193893, "label": "$193.9B"},
    {"q": "What was Apple Services net sales in fiscal year 2024?",       "ticker": "AAPL", "gt": 96169,  "label": "$96.2B"},
    {"q": "What was Microsoft operating income in fiscal year 2025?",     "ticker": "MSFT", "gt": 128528, "label": "$128.5B"},
]
TOL = 0.001

def extract_nums(text):
    result = []
    for m in re.finditer(r"[\$]?\s*([\d,]+\.?\d*)\s*(billion|million|trillion)?", text.lower()):
        try:
            v = float(m.group(1).replace(",", ""))
            u = m.group(2) or ""
            if "billion" in u: v *= 1000
            elif "trillion" in u: v *= 1_000_000
            if v >= 100:
                result.append(v)
        except:
            pass
    return result

def score(ans, gt):
    if not ans or len(ans) < 3:
        return False, "no_answer"
    if any(p in ans.lower() for p in ["not available", "cannot find", "not provided", "does not provide"]):
        return False, "data_not_in_corpus"
    for n in extract_nums(ans):
        if abs(n - gt) / max(abs(gt), 1) <= TOL:
            return True, "correct"
    got = [round(n) for n in extract_nums(ans)[:3]]
    return False, f"wrong_number(got {got}, want~{gt})"

p = CRAGPipeline()
print("Pipeline ready\n")
passed, results = 0, []
for i, pair in enumerate(QA_PAIRS, 1):
    print(f"[{i:02d}] {pair['ticker']} | {pair['q'][:55]}...")
    try:
        r = p.run(pair["q"], pair["ticker"])
        ans = r["answer_text"]
        lat = r["latency"]
    except Exception as e:
        ans, lat = "", 0
        print(f"  ERROR: {e}")
    ok, reason = score(ans, pair["gt"])
    if ok: passed += 1
    print(f"  {'PASS' if ok else 'FAIL'} | {pair['label']} | {reason}")
    print(f"  {ans[:100]}\n")
    results.append({**pair, "answer": ans, "passed": ok, "reason": reason})

pct = passed / len(QA_PAIRS) * 100
cats = Counter(r["reason"] for r in results if not r["passed"])
print(f"Numeric accuracy: {pct:.0f}% ({passed}/{len(QA_PAIRS)})")
for cat, n in cats.most_common():
    print(f"  {cat}: {n}")
Path("data/benchmarks").mkdir(parents=True, exist_ok=True)
ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
Path(f"data/benchmarks/bench_{ts}.json").write_text(
    json.dumps({"pct": pct, "results": results}, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

import json, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# (ticker, question, ground truth in USD millions; None = not in the filings)
QA = [
    ("AAPL", "What was Apple products net sales in fiscal year 2024?", 294866),
    ("AAPL", "What was Apple iPad net sales in fiscal year 2024?", 26694),
    ("AAPL", "What was Apple Wearables, Home and Accessories net sales in fiscal year 2024?", 37005),
    ("AAPL", "What was Apple total cost of sales in fiscal year 2024?", 210352),
    ("AAPL", "What was Apple operating income in fiscal year 2024?", 123216),
    ("AAPL", "What was Apple net income in fiscal year 2024?", 93736),
    ("AAPL", "What was Apple research and development expense in fiscal year 2024?", 31370),
    ("AAPL", "What was Apple selling, general and administrative expense in fiscal year 2024?", 26097),
    ("AAPL", "What were Apple total assets in fiscal year 2024?", 364980),
    ("AAPL", "What was Apple diluted earnings per share in fiscal year 2024?", 6.08),
    ("AAPL", "What was Apple total net sales in fiscal year 2023?", 383285),
    ("AAPL", "What was Apple net income in fiscal year 2023?", 96995),
    ("AAPL", "What was Apple iPhone net sales in fiscal year 2023?", 200583),
    ("AAPL", "What was Apple Services net sales in fiscal year 2023?", 85200),
    ("MSFT", "What was Microsoft research and development expense in fiscal year 2025?", 32488),
    ("MSFT", "What was Microsoft sales and marketing expense in fiscal year 2025?", 25654),
    ("MSFT", "What was Microsoft general and administrative expense in fiscal year 2025?", 7223),
    ("MSFT", "What was Microsoft diluted earnings per share in fiscal year 2025?", 13.64),
    ("MSFT", "What was Microsoft income before income taxes in fiscal year 2025?", 123627),
    ("MSFT", "What was Microsoft provision for income taxes in fiscal year 2025?", 21795),
    ("MSFT", "What was Microsoft total revenue in fiscal year 2024?", 245122),
    ("MSFT", "What was Microsoft operating income in fiscal year 2024?", 109433),
    ("MSFT", "What was Microsoft net income in fiscal year 2024?", 88136),
    ("MSFT", "What was Microsoft gross margin in fiscal year 2024?", 171008),
    ("AAPL", "What was Apple total net sales in fiscal year 2030?", None),
    ("MSFT", "What is Microsoft projected revenue for fiscal year 2027?", None),
    ("AAPL", "What was Apple net income in fiscal year 2019?", None),
]

def nums(text):
    out = []
    for m in re.findall(r"\d[\d,]*\.?\d*", text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out

def fmt(v):
    return f"{v:,}" if isinstance(v, int) else str(v)

def verify():
    corpus = {}
    for t in ["AAPL", "MSFT"]:
        data = json.loads(Path(f"data/embeddings/{t}_embeddings.json").read_text(encoding="utf-8"))
        corpus[t] = " ".join(c["text"] for c in data)
    known = [x for x in QA if x[2] is not None]
    bad = 0
    for t, q, v in known:
        if fmt(v) not in corpus[t]:
            bad += 1
            print("MISSING in corpus:", t, fmt(v), "|", q)
    print(f"Verified {len(known) - bad} of {len(known)} ground truths exist in the corpus")

def judge(ans, truth):
    a = ans.lower()
    if truth is None:
        return bool(re.search(r"not found|not available|cannot find|not present", a)), "should refuse"
    if isinstance(truth, float) and "million" in a:
        return False, "EPS must be in dollars"
    if re.search(r"[\d,]{4,}\s*billion", a):
        return False, "wrong unit (billion)"
    if any(abs(n - truth) / truth <= 0.001 for n in nums(ans)):
        return True, "correct"
    return False, f"wrong_number(got {nums(ans)[:3]}, want {truth})"

def main():
    from src.pipeline.crag_pipeline import CRAGPipeline
    p = CRAGPipeline()
    print("Pipeline ready\n")
    passed, fails, rows = 0, [], []
    for i, (t, q, truth) in enumerate(QA, 1):
        r = p.run(q, t)
        ok, why = judge(r["answer_text"], truth)
        passed += ok
        print(f"[{i:02d}] {t} | {q[:70]}\n  {'PASS' if ok else 'FAIL'} | {why}\n  {r['answer_text'][:90]}\n")
        if not ok:
            fails.append((i, why))
        rows.append({"n": i, "ticker": t, "question": q, "truth": truth,
                     "answer": r["answer_text"], "pass": ok, "why": why})
    pct = round(100 * passed / len(QA))
    print(f"HELD-OUT numeric accuracy: {pct}% ({passed}/{len(QA)})")
    for i, why in fails:
        print(f"  #{i}: {why}")
    Path("data/benchmarks").mkdir(parents=True, exist_ok=True)
    Path("data/benchmarks/heldout.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

if __name__ == "__main__":
    verify() if len(sys.argv) > 1 and sys.argv[1] == "verify" else main()

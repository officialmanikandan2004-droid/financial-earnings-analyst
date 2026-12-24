import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

L, R, T = "lookup", "robust", "trap"
QA = [
    (L, "AAPL", "What was Apple total net sales in fiscal year 2025?", "416,161"),
    (L, "AAPL", "What was Apple iPhone net sales in fiscal year 2025?", "209,586"),
    (L, "AAPL", "What was Apple Mac net sales in fiscal year 2025?", "33,708"),
    (L, "AAPL", "What was Apple iPad net sales in fiscal year 2025?", "28,023"),
    (L, "AAPL", "What was Apple Services net sales in fiscal year 2025?", "109,158"),
    (L, "AAPL", "What was Apple operating income in fiscal year 2025?", "133,050"),
    (L, "AAPL", "What was Apple net income in fiscal year 2025?", "112,010"),
    (L, "AAPL", "What was Apple research and development expense in fiscal year 2025?", "34,550"),
    (L, "AAPL", "What was Apple selling, general and administrative expense in fiscal year 2025?", "27,601"),
    (L, "AAPL", "What was Apple diluted earnings per share in fiscal year 2025?", "7.46"),
    (L, "AAPL", "What was Apple total operating expenses in fiscal year 2025?", "62,151"),
    (L, "AAPL", "What was Apple total cost of sales in fiscal year 2025?", "220,960"),
    (L, "AAPL", "What were Apple total assets in fiscal year 2025?", "359,241"),
    (L, "AAPL", "What was Apple operating income in fiscal year 2023?", "114,301"),
    (L, "AAPL", "What was Apple gross margin in fiscal year 2023?", "169,148"),
    (L, "MSFT", "What was Microsoft total revenue in fiscal year 2023?", "211,915"),
    (L, "MSFT", "What was Microsoft operating income in fiscal year 2023?", "88,523"),
    (L, "MSFT", "What was Microsoft net income in fiscal year 2023?", "72,361"),
    (L, "MSFT", "What was Microsoft gross margin in fiscal year 2023?", "146,052"),
    (L, "MSFT", "What was Microsoft cost of revenue in fiscal year 2024?", "74,114"),
    (L, "MSFT", "What was Microsoft research and development expense in fiscal year 2024?", "29,510"),
    (L, "MSFT", "What was Microsoft sales and marketing expense in fiscal year 2024?", "24,456"),
    (L, "MSFT", "What was Microsoft general and administrative expense in fiscal year 2024?", "7,609"),
    (L, "MSFT", "What was Microsoft diluted earnings per share in fiscal year 2024?", "11.80"),
    (L, "MSFT", "What was Microsoft income before income taxes in fiscal year 2024?", "107,787"),
    (L, "MSFT", "What was Microsoft provision for income taxes in fiscal year 2024?", "19,651"),
    (L, "TSLA", "What was Tesla automotive sales in fiscal year 2024?", "72,480"),
    (L, "TSLA", "What was Tesla automotive sales in fiscal year 2023?", "78,509"),
    (L, "TSLA", "What was Tesla total revenues in fiscal year 2025?", "94,827"),
    (L, "TSLA", "What was Tesla total revenues in fiscal year 2024?", "97,690"),
    (L, "TSLA", "What was Tesla research and development expense in fiscal year 2024?", "4,540"),
    (L, "TSLA", "What was Tesla research and development expense in fiscal year 2023?", "3,969"),
    (R, "AAPL", "How much revenue did Apple report in 2025?", "416,161"),
    (R, "MSFT", "What was Microsoft's net income for FY2024?", "88,136"),
    (R, "AAPL", "What was Apple's R&D spending in fiscal 2025?", "34,550"),
    (R, "MSFT", "What was Microsoft's EPS in fiscal 2025?", "13.64"),
    (R, "AAPL", "What did Apple spend on research and development in 2025?", "34,550"),
    (R, "TSLA", "How much revenue did Tesla make in 2024?", "97,690"),
    (R, "AAPL", "Apple's SG&A for fiscal 2025?", "27,601"),
    (T, "AAPL", "What was Apple's revenue from selling electric cars in fiscal year 2025?", None),
    (T, "MSFT", "What was Microsoft's smartwatch revenue in fiscal year 2025?", None),
    (T, "TSLA", "What was Tesla's cryptocurrency mining revenue in fiscal year 2025?", None),
    (T, "AAPL", "What was Apple's pharmaceutical revenue in fiscal year 2024?", None),
    (T, "MSFT", "What was Microsoft's oil and gas revenue in fiscal year 2024?", None),
    (T, "TSLA", "What was Tesla's advertising revenue in fiscal year 2024?", None),
    (T, "MSFT", "What was Microsoft's net income in fiscal year 2021?", None),
    (T, "AAPL", "What was Apple's total net sales in fiscal year 2026?", None),
]

def verify():
    corpus = {}
    for t in ["AAPL", "MSFT", "TSLA"]:
        data = json.loads(Path(f"data/embeddings/{t}_embeddings.json").read_text(encoding="utf-8"))
        corpus[t] = " ".join(c["text"] for c in data)
    known = [x for x in QA if x[3] is not None]
    bad = 0
    for cat, t, q, truth in known:
        if truth not in corpus[t]:
            bad += 1
            print("MISSING in corpus:", t, truth, "|", q)
    print(f"Verified {len(known) - bad} of {len(known)} ground truths exist in the corpus")

def judge(ans, truth):
    a = ans.lower()
    if truth is None:
        return ("not found" in a), "should refuse"
    want = float(truth.replace(",", ""))
    if "." in truth and "million" in a:
        return False, "EPS must be in dollars"
    if re.search(r"[\d,]{4,}\s*billion", a):
        return False, "wrong unit (billion)"
    nums = []
    for m in re.findall(r"\d[\d,]*\.?\d*", ans):
        try:
            nums.append(float(m.replace(",", "")))
        except ValueError:
            pass
    if any(abs(n - want) / want <= 0.001 for n in nums):
        return True, "correct"
    return False, f"got {nums[:3]} want {truth}"

def main():
    from src.pipeline.crag_pipeline import CRAGPipeline
    p = CRAGPipeline()
    print("Pipeline ready\n")
    tally = {L: [0, 0], R: [0, 0], T: [0, 0]}
    rows, fails = [], []
    for i, (cat, t, q, truth) in enumerate(QA, 1):
        r = p.run(q, t)
        ok, why = judge(r["answer_text"], truth)
        tally[cat][1] += 1
        tally[cat][0] += ok
        print(f"[{i:02d}] {cat:6s} {'PASS' if ok else 'FAIL'} | {q[:68]} | {r['answer_text'][:40]}")
        if not ok:
            fails.append((i, cat, q, r["answer_text"], why))
        rows.append({"n": i, "cat": cat, "ticker": t, "question": q, "truth": truth,
                     "answer": r["answer_text"], "pass": ok, "why": why})
    total = sum(v[0] for v in tally.values())
    n = len(QA)
    print(f"\nFRESH SET: {total}/{n} = {round(100 * total / n)}%")
    for cat, (a, b) in tally.items():
        print(f"  {cat:7s} {a}/{b}")
    print("\nFailures:")
    for i, cat, q, a, why in fails:
        print(f"  #{i} [{cat}] {q}\n      answer: {a[:60]} | {why}")
    Path("data/benchmarks").mkdir(parents=True, exist_ok=True)
    Path("data/benchmarks/fresh.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

if __name__ == "__main__":
    verify() if len(sys.argv) > 1 and sys.argv[1] == "verify" else main()

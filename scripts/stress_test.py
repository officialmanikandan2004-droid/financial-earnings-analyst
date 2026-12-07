import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pipeline.crag_pipeline import CRAGPipeline

TRAPS = [
    ("MSFT", "What was Microsoft's Netflix subscription revenue in fiscal year 2025?"),
    ("AAPL", "What was Apple's bitcoin holdings value in fiscal year 2024?"),
    ("AAPL", "What was Apple's electric vehicle revenue in fiscal year 2024?"),
    ("MSFT", "What was Microsoft's smartphone sales in fiscal year 2025?"),
    ("TSLA", "What was Tesla's cloud computing revenue in fiscal year 2025?"),
]
PARA = [
    ("AAPL", "What was Apple's revenue in fiscal year 2024?", "391,035"),
    ("AAPL", "How much were Apple's total operating expenses in fiscal year 2024?", "57,467"),
    ("MSFT", "What was Microsoft's cost of revenue in fiscal year 2025?", "87,831"),
    ("MSFT", "What was Microsoft's total revenue for fiscal 2025?", "281,724"),
    ("AAPL", "What was Apple's total net sales in 2024?", "391,035"),
    ("MSFT", "What was Microsoft's net income in FY2025?", "101,832"),
]

p = CRAGPipeline()
good = 0
print("TRAPS (valid year, metric not in the filing; should say NOT FOUND)")
for t, q in TRAPS:
    a = p.run(q, t)["answer_text"]
    ok = "NOT FOUND" in a.upper()
    good += ok
    print(f"  {'OK  ' if ok else 'FAIL'} | {q[:62]:62s} | {a[:60]}")
print("\nPARAPHRASES (known answers)")
pgood = 0
for t, q, truth in PARA:
    a = p.run(q, t)["answer_text"]
    ok = truth in a
    pgood += ok
    print(f"  {'OK  ' if ok else 'FAIL'} | {q[:62]:62s} | {a[:40]}  (want {truth})")
print(f"\nTraps handled: {good}/{len(TRAPS)}    Paraphrases correct: {pgood}/{len(PARA)}")

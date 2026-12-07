import json
from pathlib import Path

corpus = {}
for t in ["AAPL", "MSFT", "TSLA"]:
    corpus[t] = json.loads(Path(f"data/embeddings/{t}_embeddings.json").read_text(encoding="utf-8"))

CHECK = [
    ("AAPL", "112,010", "held-out #6 (net income)"),
    ("AAPL", "109,633", "dev #4 (gross margin)"),
    ("MSFT", "28,851", "held-out #20 (tax provision)"),
    ("MSFT", "59,661", "held-out #22 (operating income)"),
    ("MSFT", "69,773", "dev #10 (operating income)"),
    ("MSFT", "2.1 billion", "held-out #16 (sales and marketing)"),
]
for t, num, why in CHECK:
    hits = [c for c in corpus[t] if num in c["text"]]
    print("=" * 70)
    print(f"{why} -> {t} {num}: {len(hits)} chunk(s)")
    for c in hits[:2]:
        i = c["text"].find(num)
        print("  ...", c["text"][max(0, i - 160): i + 80].replace("\n", " "), "...")

print("\n" + "=" * 70)
print("Which fiscal year does each filing cover? (count of period-end dates)")
DATES = {
    "AAPL": ["September 27, 2025", "September 28, 2024"],
    "MSFT": ["June 30, 2026", "June 30, 2025", "June 30, 2024"],
    "TSLA": ["December 31, 2025", "December 31, 2024"],
}
for t, ds in DATES.items():
    text = " ".join(c["text"] for c in corpus[t])
    print(t, {d: text.count(d) for d in ds})
print("AAPL '416,161' (FY2025 net sales) occurrences:", " ".join(c["text"] for c in corpus["AAPL"]).count("416,161"))

"""
pdf_extractor.py — Extracts financial text and tables from SEC HTML filings.
Deduplicates boilerplate and catches tables using broad financial keywords.
"""
import json
import re
from pathlib import Path
from bs4 import BeautifulSoup

RAW_DIR       = Path("data/raw_filings")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Keywords for paragraph filtering
TEXT_KEYWORDS = [
    "revenue", "income", "earnings", "profit", "loss", "margin", "growth",
    "billion", "million", "fiscal", "quarter", "annual", "operating", "net",
    "gross", "cash", "assets", "liabilities", "equity", "sales", "expenses",
    "ebitda", "eps", "dividend", "shares", "segment", "guidance",
]

# Broader keywords for table filtering — includes "net sales", "$", "total"
TABLE_KEYWORDS = [
    "revenue", "income", "margin", "billion", "million", "earnings", "profit",
    "loss", "net sales", "sales", "assets", "liabilities", "equity",
    "cash flow", "operating", "gross", "ebitda", "eps", "expenses", "total", "$",
]


def extract(ticker: str) -> dict:
    html_path = RAW_DIR / f"{ticker}.html"
    print(f"\n📄 Extracting {ticker} ({html_path.stat().st_size/1024/1024:.1f} MB)...")

    soup = BeautifulSoup(html_path.read_bytes(), "html.parser")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()

    text_chunks  = []
    table_chunks = []
    seen         = set()   # dedup boilerplate

    # ── Paragraphs ───────────────────────────────────────────────
    for para in soup.find_all(["p", "div", "span"]):
        text = re.sub(r"\s+", " ", para.get_text(separator=" ", strip=True))
        if len(text) < 80 or len(text) > 3000:
            continue
        key = text[:180]
        if key in seen:
            continue
        seen.add(key)
        if any(kw in text.lower() for kw in TEXT_KEYWORDS):
            text_chunks.append({"text": text[:2000], "type": "text"})
        if len(text_chunks) >= 500:
            break

    # ── Tables ───────────────────────────────────────────────────
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if len(rows) < 2:
            continue
        rows_text = []
        for row in rows[:25]:
            cols     = row.find_all(["td", "th"])
            row_text = " | ".join(re.sub(r"\s+", " ", c.get_text(strip=True)) for c in cols)
            if row_text.strip():
                rows_text.append(row_text)
        if not rows_text:
            continue
        table_text = "\n".join(rows_text)
        if any(kw in table_text.lower() for kw in TABLE_KEYWORDS):
            table_chunks.append({"text": table_text[:2000], "type": "table"})

    all_chunks = text_chunks + table_chunks
    print(f"  ✅ {len(text_chunks)} text + {len(table_chunks)} table chunks")

    out = {"ticker": ticker, "total": len(all_chunks),
           "text_chunks": len(text_chunks), "table_chunks": len(table_chunks),
           "chunks": all_chunks}
    out_path = PROCESSED_DIR / f"{ticker}_processed.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  💾 {out_path.name}")
    return out


if __name__ == "__main__":
    print("🚀 Extracting SEC filings...")
    for ticker in ["AAPL", "MSFT", "TSLA"]:
        result = extract(ticker)
        # Quick verify — check if $391,035 (AAPL revenue) is in corpus
        if ticker == "AAPL":
            found = any("391,035" in c["text"] for c in result["chunks"])
            print(f"  🔍 $391,035 (AAPL FY2024 revenue) in corpus: {found}")
        if ticker == "MSFT":
            found = any("245,122" in c["text"] for c in result["chunks"])
            print(f"  🔍 $245,122 (MSFT FY2024 revenue) in corpus: {found}")
    print("\n✅ Extraction complete!")

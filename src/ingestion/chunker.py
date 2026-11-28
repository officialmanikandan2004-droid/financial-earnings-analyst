import json
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
CHUNK_SIZE = 512
OVERLAP = 50

def split_text(text):
    chunks, start = [], 0
    while start < len(text):
        chunk = text[start:start+CHUNK_SIZE].strip()
        if len(chunk) > 20:
            chunks.append(chunk)
        start += CHUNK_SIZE - OVERLAP
    return chunks

def chunk_filing(ticker, fiscal_period, filing_type="10-K"):
    in_path = PROCESSED_DIR / f"{ticker}_processed.json"
    data = json.loads(in_path.read_text(encoding="utf-8"))
    all_chunks, chunk_id = [], 0
    for item in data["chunks"]:
        text = item["text"]
        if item["type"] == "table":
            all_chunks.append({"chunk_id": f"{ticker}_{chunk_id}", "ticker": ticker, "filing_type": filing_type, "fiscal_period": fiscal_period, "type": "table", "text": text})
            chunk_id += 1
        else:
            for sub in split_text(text):
                all_chunks.append({"chunk_id": f"{ticker}_{chunk_id}", "ticker": ticker, "filing_type": filing_type, "fiscal_period": fiscal_period, "type": "text", "text": sub})
                chunk_id += 1
    out = PROCESSED_DIR / f"{ticker}_chunks.json"
    out.write_text(json.dumps(all_chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    found = any("391,035" in c["text"] for c in all_chunks) if ticker=="AAPL" else any("245,122" in c["text"] for c in all_chunks) if ticker=="MSFT" else True
    print(f"  {ticker}: {len(all_chunks)} chunks | key figure found: {found}")
    return all_chunks

if __name__ == "__main__":
    chunk_filing("AAPL", "FY-2024")
    chunk_filing("MSFT", "FY-2024")
    chunk_filing("TSLA", "FY-2025")
    print("Done!")

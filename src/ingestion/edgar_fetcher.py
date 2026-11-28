"""
edgar_fetcher.py — Downloads SEC 10-K filings from EDGAR.
Fetches CIK, finds latest filing, downloads the HTML document.
"""
import httpx
import json
import time
from pathlib import Path

SEC_HEADERS = {"User-Agent": "Manikandan officialmanikandan2004@gmail.com"}
DATA_DIR    = Path("data/raw_filings")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_cik(ticker: str) -> str:
    url  = "https://www.sec.gov/files/company_tickers.json"
    resp = httpx.get(url, headers=SEC_HEADERS, timeout=30)
    for entry in resp.json().values():
        if entry["ticker"].upper() == ticker.upper():
            cik = str(entry["cik_str"]).zfill(10)
            print(f"  ✅ CIK for {ticker}: {cik}")
            return cik
    raise ValueError(f"Ticker {ticker} not found")


def get_latest_10k(cik: str) -> dict:
    url  = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = httpx.get(url, headers=SEC_HEADERS, timeout=30)
    data = resp.json()
    filings = data["filings"]["recent"]
    for i, form in enumerate(filings["form"]):
        if form == "10-K":
            return {
                "form":      form,
                "date":      filings["filingDate"][i],
                "accession": filings["accessionNumber"][i],
                "primary":   filings["primaryDocument"][i],
            }
    raise ValueError(f"No 10-K found for CIK {cik}")


def download_filing(ticker: str) -> Path | None:
    print(f"\n📥 {ticker}...")
    cik     = get_cik(ticker)
    filing  = get_latest_10k(cik)
    print(f"  📅 {filing['date']} | {filing['accession']}")

    acc_clean = filing["accession"].replace("-", "")
    doc_url   = (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{int(cik)}/{acc_clean}/{filing['primary']}"
    )
    print(f"  📄 {filing['primary']}")
    resp = httpx.get(doc_url, headers=SEC_HEADERS, timeout=120)
    if resp.status_code != 200:
        print(f"  ❌ HTTP {resp.status_code}")
        return None

    save_path = DATA_DIR / f"{ticker}.html"
    save_path.write_bytes(resp.content)
    size_mb = len(resp.content) / 1024 / 1024
    print(f"  ✅ Saved {save_path.name} ({size_mb:.1f} MB)")
    return save_path


if __name__ == "__main__":
    print("🚀 Downloading SEC 10-K filings...")
    for ticker in ["AAPL", "MSFT", "TSLA"]:
        download_filing(ticker)
        time.sleep(1)
    print("\n✅ All filings downloaded!")
    for f in DATA_DIR.glob("*.html"):
        print(f"   {f.name}  {f.stat().st_size/1024/1024:.1f} MB")

"""
embedder.py — Generates nomic-embed-text embeddings for SEC filing chunks.
Runs via Ollama locally — uses RTX 3050 GPU for fast embedding.
"""
import json
from pathlib import Path
from tqdm import tqdm
import ollama

PROCESSED_DIR  = Path("data/processed")
EMBEDDINGS_DIR = Path("data/embeddings")
EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = "nomic-embed-text"


def embed_ticker(ticker: str) -> int:
    chunks_path = PROCESSED_DIR / f"{ticker}_chunks.json"
    if not chunks_path.exists():
        print(f"❌ {chunks_path} not found — run chunker.py first")
        return 0

    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    print(f"\n📊 Embedding {ticker} ({len(chunks)} chunks)...")

    results = []
    for chunk in tqdm(chunks, desc=ticker):
        text = chunk["text"].strip()
        if not text:
            continue
        resp = ollama.embeddings(model=EMBED_MODEL, prompt=text)
        results.append({
            "chunk_id":      chunk["chunk_id"],
            "ticker":        chunk["ticker"],
            "filing_type":   chunk["filing_type"],
            "fiscal_period": chunk["fiscal_period"],
            "type":          chunk["type"],
            "text":          text,
            "embedding":     resp["embedding"],
        })

    out_path = EMBEDDINGS_DIR / f"{ticker}_embeddings.json"
    out_path.write_text(
        json.dumps(results, ensure_ascii=False),
        encoding="utf-8"
    )
    print(f"  ✅ {len(results)} embeddings saved → {out_path.name}")
    return len(results)


if __name__ == "__main__":
    print("🚀 Generating embeddings with nomic-embed-text...")
    print("⏳ GPU accelerated — should be fast\n")
    total = 0
    for ticker in ["AAPL", "MSFT", "TSLA"]:
        total += embed_ticker(ticker)
    print(f"\n✅ Done! Total embeddings: {total}")
    for f in EMBEDDINGS_DIR.glob("*.json"):
        size = f.stat().st_size / 1024 / 1024
        print(f"   {f.name}  {size:.1f} MB")

"""
setup_qdrant.py — Creates Qdrant collection and uploads all embeddings.
Uses one global ID counter across all tickers to avoid ID collisions.
"""
import json
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

QDRANT_URL      = "http://localhost:6333"
COLLECTION_NAME = "sec_filings"
VECTOR_SIZE     = 768
EMBEDDINGS_DIR  = Path("data/embeddings")
TICKERS         = ["AAPL", "MSFT", "TSLA"]


def main():
    client = QdrantClient(url=QDRANT_URL)
    print("✅ Connected to Qdrant")

    # Recreate collection fresh
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
        print(f"🗑️  Deleted old collection")

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )
    print(f"✅ Created collection '{COLLECTION_NAME}'")

    # Load all chunks with ONE global ID counter
    global_id = 0
    all_points = []

    for ticker in TICKERS:
        path = EMBEDDINGS_DIR / f"{ticker}_embeddings.json"
        if not path.exists():
            print(f"❌ Missing {path}")
            continue
        chunks = json.loads(path.read_text(encoding="utf-8"))
        for chunk in chunks:
            if not chunk.get("embedding") or not chunk.get("text"):
                continue
            all_points.append(PointStruct(
                id=global_id,
                vector=chunk["embedding"],
                payload={
                    "ticker":        chunk.get("ticker", ticker),
                    "fiscal_period": chunk.get("fiscal_period", ""),
                    "filing_type":   chunk.get("filing_type", "10-K"),
                    "type":          chunk.get("type", "text"),
                    "text":          chunk.get("text", "")[:2000],
                },
            ))
            global_id += 1
        print(f"  📦 {ticker}: loaded {len(chunks)} chunks")

    # Upload in batches
    batch_size = 100
    for i in range(0, len(all_points), batch_size):
        client.upsert(collection_name=COLLECTION_NAME, points=all_points[i:i+batch_size])

    # Verify counts per ticker
    info = client.get_collection(COLLECTION_NAME)
    print(f"\n📊 Total points in Qdrant: {info.points_count}")
    print(f"   Expected: {len(all_points)}")
    print(f"   Match: {info.points_count == len(all_points)}")

    # Verify ticker filtering works
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    for ticker in TICKERS:
        result = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(must=[FieldCondition(key="ticker", match=MatchValue(value=ticker))]),
            limit=1,
        )
        # Count by scrolling
        count_result = client.count(
            collection_name=COLLECTION_NAME,
            count_filter=Filter(must=[FieldCondition(key="ticker", match=MatchValue(value=ticker))]),
        )
        print(f"   {ticker}: {count_result.count} points")

    print("\n✅ Qdrant setup complete!")


if __name__ == "__main__":
    main()

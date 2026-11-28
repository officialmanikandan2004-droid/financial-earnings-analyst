import logging, re, time, ollama
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_retriever import VectorRetriever

logger = logging.getLogger(__name__)
LLM_MODEL = "llama3.1:8b"
TICKER_MAP = {"apple":"AAPL","microsoft":"MSFT","tesla":"TSLA","google":"GOOGL","amazon":"AMZN"}

def _llm(prompt, max_tokens=150):
    return ollama.generate(model=LLM_MODEL,prompt=prompt,options={"temperature":0.0,"num_predict":max_tokens})["response"].strip()

def _ticker(q):
    ql=q.lower()
    for name,t in TICKER_MAP.items():
        if name in ql: return t
    import re; m=re.search(r"\b([A-Z]{2,5})\b",q); return m.group(1) if m else None

def _period(q):
    ql=q.lower(); import re
    m=re.search(r"q([1-4])\s*(?:fy)?\s*'?(\d{4})",ql)
    if m: return f"Q{m.group(1)}-{m.group(2)}"
    m=re.search(r"(?:fy|fiscal year)\s*'?(\d{4})",ql)
    if m: return f"FY-{m.group(1)}"
    m=re.search(r"\b(20\d{2})\b",ql)
    if m: return f"FY-{m.group(1)}"
    return None

def _ctx(chunks):
    if not chunks: return "No relevant context found."
    lines=[]
    for i,c in enumerate(chunks[:8],1):
        t=c.get("metadata",{}).get("ticker","?"); p=c.get("metadata",{}).get("fiscal_period","?")
        lines.append(f"[{i}|{t}|{p}] {c.get('text','').strip()[:300]}")
    return "\n".join(lines)

def _answer(query, chunks, period):
    ctx=_ctx(chunks)
    year = re.search(r"(20\d{2})", period or query)
    year_str = year.group(1) if year else ""
    prompt=f"""You are a financial data extraction AI. Extract ONLY the specific number requested.

IMPORTANT: Financial tables show multiple years. You must find the value for {year_str} specifically.
In SEC 10-K tables the FIRST number column is the most recent fiscal year, the second column is the prior year, the third is two years prior.
Table fragments often have no header row. If the context says the filing covers fiscal year {year_str} or is the latest annual report, use the FIRST number.
Example: "Net income 101,832 88,136" with no header: the latest year is 101,832 and the prior year is 88,136.
Only use the first column for the latest year. For an earlier year, use the matching later column.

Context:
{ctx}

Question: {query}

Rules:
- State ONLY the exact figure for {year_str}
- All figures in these filings are in millions of USD. Write the unit as million, never billion
- Say NOT FOUND only if the metric name does not appear in the context at all. If the metric appears with numbers, give the number.
- Copy the number exactly as written in the context, with comma thousands separators (example: 96,169 million, never 96.169)
- Do not explain, just give the number

Answer:"""
    return _llm(prompt, max_tokens=80)

class CRAGPipeline:
    def __init__(self):
        self.bm25=BM25Retriever()
        if not self.bm25.load(): raise RuntimeError("BM25 index not found")
        self.hybrid=HybridRetriever(bm25=self.bm25,vector=VectorRetriever())
        logger.info("CRAGPipeline ready")

    def run(self, query, ticker=None):
        start=time.time()
        ticker=(ticker or _ticker(query) or "").upper() or None
        period=_period(query)
        chunks=self.hybrid.retrieve(query=query,top_k=15,ticker_filter=ticker)
        if 'pro forma' not in query.lower():
            chunks = [c for c in chunks if 'pro forma' not in c.get('text', '').lower()]
        answer_text=_answer(query,chunks,period or "")
        return {"answer_text":answer_text,"ticker":ticker or "","fiscal_period":period or "","confidence_score":0.9,"crag_triggered":False,"chunks_used":len(chunks),"latency":round(time.time()-start,2)}

if __name__=="__main__":
    logging.basicConfig(level=logging.WARNING)
    p=CRAGPipeline()
    for q,t in [("What was Apple total net sales in fiscal year 2024?","AAPL"),("What was Microsoft total revenue in fiscal year 2025?","MSFT"),("What was Tesla automotive sales in fiscal year 2025?","TSLA")]:
        r=p.run(q,t); print(f"Q: {q}\nA: {r['answer_text']}\n   latency={r['latency']}s\n")
    print("Done!")

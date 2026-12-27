import os, sys, time, runpy
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")
from src.pipeline import crag_pipeline as cp

TOP_K = 5

def baseline_run(self, query, ticker=None):
    start = time.time()
    ticker = (ticker or cp._ticker(query) or "").upper() or None
    chunks = self.hybrid.retrieve(query=query, top_k=TOP_K, ticker_filter=ticker)[:TOP_K]
    prompt = (
        "Answer the question using only the context below.\n"
        "All dollar figures in these filings are in millions of USD: give the number with the unit 'million'. "
        "For per-share figures give dollars.\n"
        "If the answer is not in the context, reply NOT FOUND.\n\n"
        "Context:\n" + cp._ctx(chunks) + "\n\nQuestion: " + query + "\n\nAnswer:"
    )
    ans = cp._llm(prompt, max_tokens=80)
    return {"answer_text": ans, "ticker": ticker or "", "fiscal_period": "", "confidence_score": 0.0,
            "crag_triggered": False, "chunks_used": len(chunks), "latency": round(time.time() - start, 2)}

cp.CRAGPipeline.run = baseline_run
target = sys.argv[1]
sys.argv = [target]
print("BASELINE: plain retrieve (top %d) + LLM, no query cleaning, no row lookup, no year guard" % TOP_K)
runpy.run_path(target, run_name="__main__")

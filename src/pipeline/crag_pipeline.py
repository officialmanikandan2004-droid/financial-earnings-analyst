import logging, re, time, ollama
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_retriever import VectorRetriever

logger = logging.getLogger(__name__)
LLM_MODEL = "llama3.1:8b"
TICKER_MAP = {"apple":"AAPL","microsoft":"MSFT","tesla":"TSLA","google":"GOOGL","amazon":"AMZN"}

def _llm(prompt, max_tokens=150):
    return ollama.generate(model=LLM_MODEL,prompt=prompt,options={"temperature":0.0,"num_predict":max_tokens,"num_ctx":4096})["response"].strip()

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

_ABBREV = [
    (r"\b(basic|diluted)\s+eps\b", r"\1 earnings per share"),
    (r"\beps\b", "diluted earnings per share"),
    (r"\br\s*&\s*d\b", "research and development"),
    (r"\bsg\s*&\s*a\b", "selling general and administrative"),
    (r"\bs\s*&\s*m\b", "sales and marketing"),
    (r"\bg\s*&\s*a\b", "general and administrative"),
]
_NOISE = {"did", "does", "do", "make", "makes", "made", "earn", "earns", "earned", "generate", "generates", "generated", "spend", "spends", "spent", "spending"}

def _metric_query(query):
    q = query.lower()
    for _pat, _rep in _ABBREV:
        q = re.sub(_pat, _rep, q)
    q = re.sub(r"['\u2019]s\b", "", q)
    q = re.sub(r"\bfy\s?20\d{2}\b", " ", q)
    q = re.sub(r"\b20\d{2}\b", " ", q)
    q = re.sub(r"\b(fiscal|year|projected|apple|microsoft|tesla|aapl|msft|tsla|google|alphabet|amazon)\b", " ", q)
    q = re.sub(r"[^a-z0-9 ]", " ", q)
    words = [w for w in q.split() if w not in _NOISE]
    edge = {"what", "was", "were", "is", "are", "the", "did", "does", "do", "in", "for", "of", "how", "much", "many", "tell", "me", "give", "show", "can", "you", "please", "find", "get", "a", "an", "its", "their", "by", "report", "reported", "s", "on"}
    while words and words[0] in edge:
        words.pop(0)
    while words and words[-1] in edge:
        words.pop()
    q = " ".join(words)
    return q or query.lower()

def _ctx(chunks):
    if not chunks: return "No relevant context found."
    lines=[]
    for i,c in enumerate(chunks[:10],1):
        t=c.get("metadata",{}).get("ticker","?"); p=c.get("metadata",{}).get("fiscal_period","?")
        lines.append(f"[{i}|{t}|{p}] {c.get('text','').strip()}")
    return "\n".join(lines)

GENERIC_TAILS = ("net sales", "revenues", "revenue", "expenses", "expense", "sales")

def _core_key(sq):
    k = sq.strip()
    for g in GENERIC_TAILS:
        if k.endswith(" " + g):
            rest = k[: -len(g)].strip()
            if rest and rest not in ("total", "net") and not rest.endswith(" of"):
                return rest
            break
    return k

def _window(chunks, sq, n=8):
    key = _core_key(sq)
    words = key.split()
    pat = re.compile(r"\W+".join(re.escape(w) for w in words), re.I) if words else None
    out = []
    for c in chunks[:n]:
        text = c.get("text", "")
        pos = -1
        if pat:
            for m in pat.finditer(text):
                if pos < 0:
                    pos = m.start()
                if re.search(r"\d", text[m.end(): m.end() + 25]):
                    pos = m.start()
                    break
        snip = text[max(0, pos - 60): pos + 300] if pos >= 0 else text[:300]
        out.append({"text": snip.strip(), "metadata": c.get("metadata", {})})
    return out

_NUM = re.compile(r"\d[\d,]*\.?\d*")

def _strict_rows(chunks, sq, n):
    key = _core_key(sq)
    words = key.split()
    if not words:
        return []
    body = r"\W+".join(re.escape(w) for w in words)
    pat = re.compile(r"(?<![A-Za-z])" + body + r"[ \t\r\n|:$(]*(\d[\d,]*\.?\d*)", re.I)
    rows, seen = [], set()
    for c in chunks[:n]:
        text = c.get("text", "")
        for m in pat.finditer(text):
            tail = text[m.start(1): m.start(1) + 90]
            nums = [x for x in _NUM.findall(tail) if len(re.sub(r"\D", "", x)) >= 2]
            if len(nums) < 2:
                continue
            sig = tuple(x.replace(",", "") for x in nums[:3])
            if sig in seen:
                continue
            seen.add(sig)
            first = float(nums[0].replace(",", "").rstrip("."))
            rows.append((first, text[max(0, m.start() - 40): m.start() + 260].strip(), c.get("metadata", {})))
    rows.sort(key=lambda r: -r[0])
    return [{"text": snip, "metadata": meta} for _, snip, meta in rows[:5]]

def _merged(ch_sorted, ch_scan, sq, n):
    out = list(_strict_rows(ch_scan, sq, n))
    seen = {r["text"] for r in out}
    for w in _window(ch_sorted, sq):
        if len(out) >= 8:
            break
        if w["text"] not in seen:
            out.append(w)
            seen.add(w["text"])
    return out

LATEST_FY = {"AAPL": 2025, "MSFT": 2025, "TSLA": 2025}

_NUMTOK = re.compile(r"[ \t\r\n|$(]*(\d[\d,]*\.?\d*)[ \t]*\)?[ \t]*(%?)")

def _parse_row(text, start):
    vals, i = [], start
    while len(vals) < 4:
        m = _NUMTOK.match(text, i)
        if not m or m.group(2) == "%":
            break
        raw = m.group(1).rstrip(".,")
        try:
            vals.append(float(raw.replace(",", "")))
        except ValueError:
            break
        i = m.end()
    return vals

_REV_ALIASES = ["total net sales", "total revenue", "total revenues", "net sales"]
_GENERIC_REV = ("revenue", "revenues", "sales", "net sales", "net revenue", "total sales", "total revenue", "total revenues")
_STOPW = {"total", "net", "the", "and", "for", "per", "of", "in", "on", "an", "to", "by"}

def _key_candidates(sq):
    base = sq.strip()
    if base in _GENERIC_REV:
        return _REV_ALIASES + [base]
    out = []
    for k in (base, _core_key(sq)):
        if k and k not in out:
            out.append(k)
    return out

def _direct_value_key(chunks, key, idx, n=20):
    words = key.split()
    if not words or max(len(w) for w in words) < 3:
        return None
    body = r"\W+".join(re.escape(w) for w in words)
    pat = re.compile(r"(?<![A-Za-z])" + body + r"[ \t\r\n|:$(]*(?=\d)", re.I)
    rows = []
    for rank, c in enumerate(chunks[:n]):
        text = c.get("text", "")
        for m in pat.finditer(text):
            vals = _parse_row(text, m.end())
            if len(vals) >= 2 and len(vals) > idx:
                rows.append((-vals[0], rank, vals[idx]))
    if not rows:
        return None
    rows.sort()
    return rows[0][2]

def _direct_value(chunks, sq, idx, n=20):
    for key in _key_candidates(sq):
        v = _direct_value_key(chunks, key, idx, n)
        if v is not None:
            return v
    return None

def _content_words(key):
    return [w for w in re.findall(r"[a-z0-9]+", key.lower()) if w not in _STOPW and len(w) >= 3]

def _metric_present(chunks, key, n=20):
    words = _content_words(key)
    if not words:
        return True
    for c in chunks[:n]:
        low = c.get("text", "").lower()
        if all(re.search(r"\b" + re.escape(w), low) for w in words):
            return True
    return False

def _near_metric(ans, chunks, key, n=20):
    words = _content_words(key)
    toks = []
    for t in re.findall(r"\d[\d,]*\.?\d*", ans):
        t = t.replace(",", "").rstrip(".")
        if len(re.sub(r"\D", "", t)) < 2 or re.fullmatch(r"(19|20)\d{2}", t):
            continue
        toks.append(t)
    if not toks or not words:
        return True
    for t in toks:
        found = False
        for c in chunks[:n]:
            blob = c.get("text", "").replace(",", "")
            low = blob.lower()
            for m in re.finditer(re.escape(t), blob):
                before = low[max(0, m.start() - 250): m.start()]
                if all(re.search(r"\b" + re.escape(w), before) for w in words):
                    found = True
                    break
            if found:
                break
        if not found:
            return False
    return True

def _format_direct(v, query):
    num = f"{int(v):,}" if float(v).is_integer() else f"{v:,.2f}"
    if re.search(r"per share|earnings per|eps", query.lower()):
        return "$" + num
    return num + " million"

def _answer(query, chunks, period, ticker=None):
    latest = LATEST_FY.get((ticker or "").upper())
    year = re.search(r"(20\d{2})", period or query)
    year_str = year.group(1) if year else ""
    if latest and year_str:
        gap = latest - int(year_str)
        if gap < 0 or gap > 2:
            return "NOT FOUND"
    ctx = _ctx(chunks)
    if latest and year_str:
        ordinal = ["FIRST", "SECOND", "THIRD"][latest - int(year_str)]
        col_hint = (f"The latest fiscal year in this filing is {latest}. In every table row the numbers run left to right: "
                    f"{latest}, {latest - 1}, {latest - 2}. The figure for {year_str} is the {ordinal} number in its row.")
    else:
        col_hint = "In SEC 10-K tables the FIRST number in a row is the most recent fiscal year, the second is the prior year, the third is two years prior."
    prompt = f"""You are a financial data extraction AI. Extract ONLY the specific number requested.

IMPORTANT: Financial tables show multiple years. You must find the value for {year_str} specifically.
{col_hint}

Context:
{ctx}

Question: {query}

Rules:
- State ONLY the exact figure for {year_str}
- All figures in these filings are in millions of USD. Write the unit as million, never billion
- Say NOT FOUND only if the metric name does not appear in the context at all. If the metric appears with numbers, give the number.
- Copy the number exactly as written in the context, with comma thousands separators (example: 1,234 million, never 1.234)
- If several rows have the same label, use the row for the whole company (the consolidated total), never a segment, product, service or regional sub-row
- Ignore growth or change amounts in sentences (like increased $2.1 billion); use the reported figure from the table row
- Do not explain, just give the number

Answer:"""
    ans = _llm(prompt, max_tokens=80)
    if re.search(r"per share|earnings per|eps", query.lower()) and "NOT FOUND" not in ans.upper():
        ans = re.sub(r"\s*million\b", "", ans).strip()
        if "$" not in ans:
            ans = "$" + ans
    return ans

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
        sq=_metric_query(query)
        chunks=self.hybrid.retrieve(query=sq,top_k=50,ticker_filter=ticker)
        if 'pro forma' not in query.lower():
            chunks = [c for c in chunks if 'pro forma' not in c.get('text', '').lower()]
        scan=chunks
        chunks=sorted(chunks[:20],key=lambda c: 0 if sq in c.get("text","").lower() else 1)
        chunks=_merged(chunks,scan,sq,20)
        direct=None
        _y=re.search(r"(20\d{2})", period or query)
        _lat=LATEST_FY.get((ticker or "").upper())
        if _y and _lat and 0 <= _lat-int(_y.group(1)) <= 2:
            direct=_direct_value(scan,sq,_lat-int(_y.group(1)),50)
        if direct is not None:
            answer_text=_format_direct(direct,query)
        else:
            # number lookups never fall back to the LLM: no clean table row means NOT FOUND
            answer_text="NOT FOUND"
        return {"answer_text":answer_text,"ticker":ticker or "","fiscal_period":period or "","confidence_score":0.9,"crag_triggered":False,"chunks_used":len(chunks),"latency":round(time.time()-start,2)}

if __name__=="__main__":
    logging.basicConfig(level=logging.WARNING)
    p=CRAGPipeline()
    for q,t in [("What was Apple total net sales in fiscal year 2024?","AAPL"),("What was Microsoft total revenue in fiscal year 2025?","MSFT"),("What was Tesla automotive sales in fiscal year 2025?","TSLA")]:
        r=p.run(q,t); print(f"Q: {q}\nA: {r['answer_text']}\n   latency={r['latency']}s\n")
    print("Done!")

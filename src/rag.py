"""Compact policy RAG demo. Uses TF-IDF vectors locally; OpenAI is optional."""
from pathlib import Path
import json, re, hashlib, os
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
POLICY_DIR = ROOT / "data" / "policies"
INDEX_PATH = ROOT / "data" / "index.json"
FALLBACK = "I don't have information on that"
THRESHOLD = 0.005

def load_documents():
    docs=[]
    for path in sorted(POLICY_DIR.glob("*.txt")):
        raw=path.read_text(encoding="utf-8")
        dept=re.search(r"Department:\s*([^|]+)", raw)
        year=re.search(r"Year:\s*(\d+)", raw)
        page=re.search(r"Page:\s*(\d+)", raw)
        body=raw.split("\n",1)[1] if "\n" in raw else raw
        docs.append({"id": hashlib.sha256((path.name+raw).encode()).hexdigest()[:16],
                     "text": body, "source": path.name, "page": int(page.group(1)) if page else 1,
                     "department": dept.group(1).strip() if dept else "General",
                     "year": int(year.group(1)) if year else 2026})
    return docs

def chunks_from_docs(docs, max_words=75, overlap=12):
    chunks=[]
    for d in docs:
        words=d["text"].split()
        for start in range(0, len(words), max_words-overlap):
            part=" ".join(words[start:start+max_words])
            if not part: continue
            cid=hashlib.sha256((d["id"]+str(start)+part).encode()).hexdigest()[:16]
            chunks.append({**d, "id":cid, "text":part})
    return chunks

def index_documents():
    chunks=chunks_from_docs(load_documents())
    INDEX_PATH.parent.mkdir(exist_ok=True)
    # Stable IDs + overwrite make repeated indexing idempotent.
    INDEX_PATH.write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    return chunks

def load_index():
    if not INDEX_PATH.exists(): return index_documents()
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))

def fit_context(chunks, budget=180):
    """Greedily fit chunks under a simple whitespace-token budget."""
    chosen=[]; used=0
    for c in chunks:
        cost=len(c["text"].split())
        if used+cost <= budget:
            chosen.append(c); used += cost
    return chosen

class Retriever:
    def __init__(self, chunks=None):
        self.chunks=chunks or load_index()
        self.vectorizer=TfidfVectorizer(stop_words="english", ngram_range=(1,2))
        self.matrix=self.vectorizer.fit_transform([c["text"] for c in self.chunks])
        try:
            from rank_bm25 import BM25Okapi
            self.bm25=BM25Okapi([re.findall(r"\w+",c["text"].lower()) for c in self.chunks])
        except ImportError: self.bm25=None

    def vector(self, q, k=4, filters=None):
        scores=cosine_similarity(self.vectorizer.transform([q]), self.matrix)[0]
        return self._filter_sort([(i,float(s)) for i,s in enumerate(scores)],k,filters)

    def bm25_search(self,q,k=4,filters=None):
        if self.bm25:
            scores=self.bm25.get_scores(re.findall(r"\w+",q.lower()))
        else:
            scores=cosine_similarity(self.vectorizer.transform([q]), self.matrix)[0]
        return self._filter_sort([(i,float(s)) for i,s in enumerate(scores)],k,filters)

    def _filter_sort(self, pairs,k,filters):
        out=[]
        for i,s in pairs:
            c=self.chunks[i]
            if filters and any(c.get(key)!=val for key,val in filters.items()): continue
            out.append((c,s))
        return sorted(out,key=lambda x:x[1],reverse=True)[:k]

    def hybrid(self,q,k=4,filters=None):
        a=self.bm25_search(q, min(50,len(self.chunks)),filters)
        b=self.vector(q, min(50,len(self.chunks)),filters)
        scores=defaultdict(float); refs={}
        for results in (a,b):
            for rank,(c,_) in enumerate(results,1):
                scores[c["id"]]+=1/(60+rank); refs[c["id"]]=c
        return [(refs[cid],score) for cid,score in sorted(scores.items(),key=lambda x:x[1],reverse=True)[:k]]

    def rewritten_hybrid(self,q,k=4,filters=None):
        variants=[q, q+" policy procedure", q+" employee company rules", q+" requirements eligibility"]
        scores=defaultdict(float); refs={}
        for query in variants:
            for rank,(c,_) in enumerate(self.hybrid(query, min(50,len(self.chunks)),filters),1):
                scores[c["id"]]+=1/(60+rank); refs[c["id"]]=c
        return [(refs[cid],score) for cid,score in sorted(scores.items(),key=lambda x:x[1],reverse=True)[:k]]

def make_context(results):
    return "\n".join(f'[Source: {c["source"]}, Page {c["page"]}] {c["text"]}' for c,_ in results)

def answer(question,k=4,budget=180,retriever=None, use_llm=True, filters=None):
    r=retriever or Retriever()
    hits=r.hybrid(question,k,filters)
    # RRF always returns a rank score, even for unrelated queries. Add an evidence
    # gate using vector similarity and meaningful term overlap before generation.
    vector_hits=r.vector(question,1,filters)
    stop={"what","who","when","where","how","many","is","the","a","an","of","to","for","on","in","do","does","i","we","can","are","was","won"}
    q_terms={w for w in re.findall(r"\\w+",question.lower()) if w not in stop and len(w)>2}
    top_terms=set(re.findall(r"\\w+",hits[0][0]["text"].lower())) if hits else set()
    overlap=len(q_terms & top_terms)
    similarity=vector_hits[0][1] if vector_hits else 0.0
    if not hits or hits[0][1] < THRESHOLD or (similarity < 0.22 and overlap < 2):
        return {"answer":FALLBACK,"sources":[],"retrieved":hits}
    selected=fit_context([c for c,_ in hits],budget)
    if not selected: return {"answer":FALLBACK,"sources":[],"retrieved":hits}
    context=make_context([(c,1) for c in selected])
    prompt=("Answer ONLY using the context. If the answer is not explicitly supported, "
            f"say '{FALLBACK}'. Cite every factual sentence using [Source: filename, Page n].\n\n"
            f"Context:\n{context}\n\nQuestion: {question}")
    response=None
    if use_llm and os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            response=OpenAI().chat.completions.create(
                model=os.getenv("OPENAI_MODEL","gpt-4o-mini"),
                messages=[{"role":"user","content":prompt}],temperature=0
            ).choices[0].message.content
        except Exception:
            response=None
    if not response:
        # Safe local demonstration: return the best matching supporting chunk.
        response=f'{selected[0]["text"]} [Source: {selected[0]["source"]}, Page {selected[0]["page"]}]'
    return {"answer":response,"sources":[{"source":c["source"],"page":c["page"]} for c in selected],"retrieved":hits}

def validate_citations(text, retrieved):
    allowed={(c["source"],c["page"]) for c,_ in retrieved}
    found=re.findall(r"\[Source:\s*([^,\]]+),\s*Page\s*(\d+)\]",text)
    return [{"citation":f"{s}, Page {p}","valid":(s.strip(),int(p)) in allowed} for s,p in found]

def rerank(query, results, top_n=5):
    """Cross-encoder when installed; deterministic TF-IDF score fallback otherwise."""
    try:
        from sentence_transformers import CrossEncoder
        model=CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        pairs=[(query,c["text"]) for c,_ in results[:50]]
        scores=model.predict(pairs)
        ranked=sorted(zip([c for c,_ in results[:50]],scores),key=lambda x:x[1],reverse=True)
        return [(c,float(s)) for c,s in ranked[:top_n]]
    except Exception:
        q=set(re.findall(r"\w+",query.lower()))
        ranked=sorted(results[:50],key=lambda x:len(q & set(re.findall(r"\w+",x[0]["text"].lower()))),reverse=True)
        return ranked[:top_n]

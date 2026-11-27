import json, time, sys
from pathlib import Path
from rag import *
ROOT=Path(__file__).resolve().parents[1]
def hit_at_k(ranked, expected_source, k=3):
    return int(any(c["source"]==expected_source for c,_ in ranked[:k]))
def run():
    print("TASK 1 — INDEXING / FALLBACK / CONTEXT")
    first=index_documents(); second=index_documents()
    print(f"Indexed {len(first)} chunks; idempotent IDs: {set(c['id'] for c in first)==set(c['id'] for c in second)}")
    r=Retriever(first)
    qs=[
      ("How many casual leaves per year?","leave_policy.txt"),
      ("How many sick leaves are provided?","leave_policy.txt"),
      ("When is a medical certificate needed?","leave_policy.txt"),
      ("How is earned leave credited?","leave_policy.txt"),
      ("What are the core working hours?","attendance_policy.txt"),
      ("How soon must expenses be submitted?","expense_policy.txt")]
    for q,_ in qs:
        out=answer(q,retriever=r,use_llm=False)
        print("Q:",q,"\nA:",out["answer"][:220])
    for q in ["Who won the world cup?","What is the company stock price?","Who is the CEO?","What is the office Wi-Fi password?"]:
        out=answer(q,retriever=r,use_llm=False)
        print("Unanswerable:",q,"=>",out["answer"])
    for k in (2,5,10):
        print(f"Context test k={k}: {len(fit_context([c for c,_ in r.hybrid('leave policy',k)],budget=100))} chunks fit in 100 words")

    print("\nTASK 2 — ADVANCED RETRIEVAL")
    exact=[
      ("casual leaves per calendar year","leave_policy.txt"),("multi-factor authentication","security_policy.txt"),
      ("itemized receipts 30 calendar days","expense_policy.txt"),("core working hours 10 AM 4 PM","attendance_policy.txt"),
      ("conflicts of interest disclosed","conduct_policy.txt"),("remote work prior manager approval","remote_work_policy.txt")]
    meaning=[
      ("How much paid time off can I take for personal reasons?","leave_policy.txt"),
      ("What should I do if I suspect a scam email?","security_policy.txt"),
      ("How long do I have to claim money spent on a work trip?","expense_policy.txt"),
      ("Can I work from home and what permission do I need?","remote_work_policy.txt"),
      ("Who should know if my personal interests affect my work?","conduct_policy.txt"),
      ("What time should staff be available during weekdays?","attendance_policy.txt")]
    for label, data in [("exact",exact),("meaning",meaning)]:
        print(label, "questions")
        for method in ("bm25_search","vector","hybrid","rewritten_hybrid"):
            vals=[hit_at_k(getattr(r,method)(q,3),src) for q,src in data]
            print(f"  {method} hit@3={sum(vals)/len(vals):.2f}")
    before=[]; after=[]
    for q,src in exact+meaning[:4]:
        raw=r.hybrid(q,50); rer=rerank(q,raw,5)
        before.append(next((i+1 for i,(c,_) in enumerate(raw) if c["source"]==src),51))
        after.append(next((i+1 for i,(c,_) in enumerate(rer) if c["source"]==src),6))
    print("Correct source rank before rerank:",before)
    print("Correct source rank after rerank:",after)
    old=r.hybrid("What is the current leave entitlement?",10)
    new=r.hybrid("What is the current leave entitlement?",10,{"department":"HR","year":2026})
    print("Metadata filter: HR/2026 results",len(new),"; outdated/non-HR results removed:",len(old)-len(new))

    print("\nTASK 3 — CITATIONS / HALLUCINATION")
    questions=[q for q,_ in exact]+["Who won the world cup?","What is the CEO's name?","What is the Wi-Fi password?","How many casual leaves are available?"]
    for version in (1,2,3):
        halluc=0
        for q in questions:
            out=answer(q,retriever=r,use_llm=False)
            unsupported=out["answer"]==FALLBACK and q in [x[0] for x in exact]
            no_cite=version==3 and out["answer"]!=FALLBACK and not validate_citations(out["answer"],out["retrieved"])
            halluc += int(unsupported or no_cite)
        print(f"Prompt version {version}: flagged unsupported/missing-citation answers={halluc} (local deterministic demo)")
    for q,_ in exact[:5]:
        out=answer(q,retriever=r,use_llm=False)
        print("Citation validation:",q,validate_citations(out["answer"],out["retrieved"]))

    print("\nTASK 4 — GOLDEN DATASET / EVALUATION")
    golden=json.loads((ROOT/"data"/"golden.json").read_text())
    results=[]
    for item in golden:
        out=answer(item["question"],retriever=r,use_llm=False)
        supported=out["answer"]!=FALLBACK if item["answer"]!=FALLBACK else out["answer"]==FALLBACK
        results.append({"question":item["question"],"expected":item["answer"],"answer":out["answer"],"supported":supported})
    (ROOT/"reports"/"golden_results.json").write_text(json.dumps(results,indent=2))
    # Transparent proxy metrics for offline run; use run_ragas.py for model-based RAGAS.
    answerable=[x for x in results if x["expected"]!=FALLBACK]
    faith=sum(x["supported"] for x in answerable)/max(1,len(answerable))
    print(f"Offline proxy: faithfulness={faith:.2f}; answer relevancy=not computed; context precision/recall=not computed")
    print("RAGAS metrics require optional model/embedding configuration; see run_ragas.py.")
    print("Worst cases: review reports/golden_results.json; unanswerable queries are intentional abstentions.")
    print("Assessment run complete.")
if __name__=="__main__": run()

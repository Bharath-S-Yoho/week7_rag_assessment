"""Optional RAGAS evaluation. Requires configured OpenAI credentials and ragas."""
import json, os
from pathlib import Path
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from rag import answer, Retriever, make_context
ROOT=Path(__file__).resolve().parents[1]
r=Retriever(); rows=[]
for item in json.loads((ROOT/"data"/"golden.json").read_text()):
    out=answer(item["question"],retriever=r)
    rows.append({"question":item["question"],"answer":out["answer"],
      "contexts":[c["text"] for c,_ in out["retrieved"]],
      "ground_truth":item["answer"]})
ds=Dataset.from_list(rows)
scores=evaluate(ds,metrics=[faithfulness,answer_relevancy,context_precision,context_recall])
print(scores)
(ROOT/"reports").mkdir(exist_ok=True)
(ROOT/"reports"/"ragas_scores.json").write_text(scores.to_pandas().to_json(orient="records",indent=2))

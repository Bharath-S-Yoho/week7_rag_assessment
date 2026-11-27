# Week 7 — RAG Weekly Assessment

Beginner-friendly, task-by-task implementation of the supplied Week 7 assessment (RAG policy Q&A). The included policy files are **synthetic demo data**, not real company policies. The expected example “12 casual leaves” is represented in the sample policy.

## Folder structure
- `data/policies/` — 8 sample policy documents
- `data/golden.json` — 15 golden questions (8 simple, 4 multi-topic/multi-chunk, 3 unanswerable)
- `src/rag.py` — loading, parsing, stable chunk IDs, indexing, vector/BM25/hybrid retrieval, RRF, query rewriting, context budget, fallback, citations and reranking
- `src/assessment.py` — runnable demonstrations for all four tasks
- `src/api.py` — protected FastAPI `POST /ask`
- `src/run_ragas.py` — optional real RAGAS evaluation
- `reports/` — generated run output

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
For the lightweight local demo, the core run needs `scikit-learn` and `rank-bm25`:
```powershell
pip install scikit-learn rank-bm25
python src/assessment.py
```
The local fallback is deterministic and does not require an API key. For LLM answers, copy `.env.example` to `.env`, set `OPENAI_API_KEY`, and load environment variables in your shell before running. Never commit `.env`.

## Run each task
```powershell
python src/assessment.py
```
This runs Task 1 indexing twice (stable-ID/idempotency check), 6 answerable and 4 unanswerable tests, context-budget checks at k=2/5/10, Task 2 retrieval comparison, RRF, reranking and metadata filter, Task 3 citation validation, and Task 4 golden-set run.

## API
```powershell
$env:API_KEY="change-this-local-demo-key"
uvicorn src.api:app --reload
```
POST `http://127.0.0.1:8000/ask` with header `X-API-Key: change-this-local-demo-key` and JSON body:
```json
{"question":"How many casual leaves per year?","k":4}
```
Interactive docs: `http://127.0.0.1:8000/docs`

## RAGAS
`python src/run_ragas.py` runs model-based RAGAS metrics (faithfulness, answer relevancy, context precision, context recall) and requires compatible RAGAS dependencies plus an LLM/embedding provider configuration. The standard offline assessment run reports transparent proxy checks and does **not** pretend those are RAGAS scores.

## Design notes / limitations
- TF-IDF is used as a lightweight local vector embedding baseline so the project runs without downloading a large model. It is not a neural embedding model.
- BM25 uses `rank_bm25`; if unavailable, a TF-IDF fallback is used.
- Cross-encoder reranking is attempted with `cross-encoder/ms-marco-MiniLM-L-6-v2`; if model download/runtime is unavailable, a simple lexical reranker is used.
- RRF uses `1 / (60 + rank)`. Query rewriting merges three alternative phrasings with RRF.
- Context budget is approximated by whitespace word count, not a model tokenizer.
- Offline answer generation is extractive. Configure an LLM key to use the “Answer ONLY using the context” prompt with a hosted model.
- The assessment's example scores are illustrative targets, not measured results. See `reports/` after running.

## Git upload
```powershell
git init
git add .
git status
git commit -m "Complete Week 7 RAG assessment"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```
If the repository already has a remote, skip `git remote add origin ...`. Use `git remote -v` to check it. Do not add `.env`, API keys, passwords, or virtual environments.

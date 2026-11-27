import os
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from .rag import answer
app=FastAPI(title="Policy Q&A RAG API",version="1.0")
class AskRequest(BaseModel):
    question:str
    k:int=4
@app.post("/ask")
def ask(body:AskRequest, x_api_key:str|None=Header(default=None)):
    expected=os.getenv("API_KEY","change-this-local-demo-key")
    if x_api_key!=expected: raise HTTPException(status_code=401,detail="Invalid or missing API key")
    result=answer(body.question,k=body.k)
    if not result["sources"]: raise HTTPException(status_code=404,detail="No supporting policy information found")
    return {"answer":result["answer"],"sources":result["sources"]}

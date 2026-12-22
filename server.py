"""Local neural inference server. Intended for loopback demonstration, not production auth."""
import argparse, time
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from agent import Model, KnowledgeBase, load_squad, run_agent
import uvicorn

ROOT=Path(__file__).resolve().parent
FILES={"index.html","app.css","app.mjs","browser_agent.mjs","model_planner.mjs","corpus.json","benchmark.html","benchmark_report.json","browser_report.json","model_report.json"}
class Query(BaseModel):
    question:str=Field(min_length=1,max_length=500)
    role:str=Field(pattern=r"^team-[012]$")
    scope:str=Field(default="",max_length=200)

def create_app(kb):
    app=FastAPI(title="Enterprise Knowledge Assistant",description="Public-demo roles are not identity authentication.")
    @app.get("/")
    def home(): return FileResponse(ROOT/"index.html")
    @app.get("/api/health")
    def health(): return {"status":"ready","passages":len(kb.docs),"authentication":"simulated roles"}
    @app.post("/api/ask")
    def ask(q:Query):
        start=time.perf_counter()
        try: r=run_agent(kb,q.question,q.role,q.scope or None)
        except ValueError as e: raise HTTPException(400,str(e))
        citations=[dict(c,passage=c["quote"]) for c in r["citations"]]
        answer=citations[0]["quote"] if citations else ("The selected role cannot access this scope." if r["status"]=="DENIED" else "No sufficiently relevant evidence was found.")
        trace=[{"action":x["action"].replace("_"," ").title(),"detail":" · ".join(f"{k}: {v}" for k,v in x.items() if k!="action"),"state":"warn" if x["action"] in ("abstain","policy_reject","planner_error") else "ok"} for x in r["trace"]]
        return dict(status=r["status"],citations=citations,answer=answer,trace=trace,latencyMs=round((time.perf_counter()-start)*1000))
    @app.get("/{file}")
    def static(file:str):
        if file not in FILES or not (ROOT/file).is_file(): raise HTTPException(404)
        return FileResponse(ROOT/file)
    return app

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dataset");p.add_argument("--embedding",required=True);p.add_argument("--reranker",required=True);p.add_argument("--port",type=int,default=8000);a=p.parse_args()
    docs,_,_=load_squad(a.dataset);kb=KnowledgeBase(docs,Model(a.embedding),Model(a.reranker));uvicorn.run(create_app(kb),host="127.0.0.1",port=a.port)

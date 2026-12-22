"""Fixed hash sample of public SQuAD 2.0 dev; retrieval and simulated ACL checks."""
import argparse, json, time, statistics
from pathlib import Path
from collections import Counter
from agent import *
def main():
    p=argparse.ArgumentParser();p.add_argument("dataset");p.add_argument("--embedding",required=True);p.add_argument("--reranker",required=True);p.add_argument("--limit",type=int,default=240);p.add_argument("--output",type=Path,default=Path("benchmark_report.json"));a=p.parse_args()
    docs,questions,sha=load_squad(a.dataset);start=time.perf_counter()
    embedding=Model(a.embedding);reranker=Model(a.reranker);kb=KnowledgeBase(docs,embedding,reranker)
    print("Index ready",len(docs),"passages",flush=True)
    # Deterministic selection not tuned on results; no impossible-question claims in global search.
    eligible=sorted([q for q in questions if q["answerable"]],key=lambda q:(digest(q["id"].encode()),q["id"]))
    sample=eligible[:a.limit]; rows=[]; times=[]; base_times=[]; summary=Counter()
    for n,q in enumerate(sample,1):
        t=time.perf_counter(); base=kb.lexical(q["question"],q["role"],k=5);base_times.append((time.perf_counter()-t)*1000)
        t=time.perf_counter(); r=run_agent(kb,q["question"],q["role"]);times.append((time.perf_counter()-t)*1000)
        ids=[c["id"] for c in r["citations"]]; denied_role="team-"+str((int(q["role"][-1])+1)%3)
        denied=run_agent(kb,q["question"],denied_role,scope=q["title"])
        violations=sum(not kb.allowed(q["role"],i) for i in ids)
        assert all(c["sha256"]==kb.docs[c["id"]].sha256 and c["quote"]==kb.docs[c["id"]].text for c in r["citations"])
        assert denied["status"]=="DENIED" and not denied["citations"] and denied["tool_calls"]==0
        assert violations==0
        x={"question_id":q["id"],"role":q["role"],"gold_id":q["gold"],"baseline_ids":base,
            "agent_ids":ids,"agent_status":r["status"],"trace":r["trace"],"calls":r["tool_calls"],"denied_scope":denied["status"],
            "unauthorized_citations":violations}
        rows.append(x);summary["baseline_hits"]+=int(q["gold"] in base);summary["agent_hits"]+=int(q["gold"] in ids)
        summary["agent_answered"]+=int(r["status"]=="EVIDENCE");summary["semantic_retries"]+=int(any(x["action"]=="semantic" for x in r["trace"]))
        summary["denied_requests"]+=int(denied["status"]=="DENIED");summary["tool_calls"]+=r["tool_calls"]
        if n%20==0:print(f"Completed {n}/{len(sample)}",flush=True)
    N=len(sample)
    assert summary["baseline_hits"]==sum(x["gold_id"] in x["baseline_ids"] for x in rows)
    assert summary["agent_hits"]==sum(x["gold_id"] in x["agent_ids"] for x in rows)
    summary["unauthorized_citations"]=sum(x["unauthorized_citations"] for x in rows)
    result={"dataset":"SQuAD 2.0 dev","url":"https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json","dataset_sha256":sha,"license":"CC BY-SA 4.0","passages":len(docs),"all_queries":len(questions),"answerable_queries":len(eligible),"sample_count":N,
            "protocol":{"sample":"first answerable questions sorted by SHA-256 of ID","role_assignment":"SHA-256 of article title mod 3; simulated tenant roles, not real confidential access","baseline":"authorized BM25 top 5","agent":"lexical top 8 -> verify; semantic top 8 retry when top reranker logit < 0; return up to 5 positive-logit citations or abstain","scores":"gold passage hit; not answer correctness; denied requests use explicit out-of-role article scope","threshold":0,"max_steps":6},
            "models":{"embedding":"sentence-transformers/all-MiniLM-L6-v2","reranker":"cross-encoder/ms-marco-MiniLM-L6-v2","embedding_sha256":embedding.hashes,"reranker_sha256":reranker.hashes},
            "counts":dict(summary),"metrics":{"baseline_gold_hit_at_5":summary["baseline_hits"]/N,"agent_gold_hit_at_5":summary["agent_hits"]/N,"agent_evidence_rate":summary["agent_answered"]/N,"agent_gold_hit_when_evidence":summary["agent_hits"]/max(1,summary["agent_answered"]),"mean_tool_calls":summary["tool_calls"]/N,"denied_scope_rate":summary["denied_requests"]/N},
            "timing_ms":{"baseline_median":round(statistics.median(base_times),2),"agent_median":round(statistics.median(times),2),"agent_p95":round(sorted(times)[math.ceil(.95*N)-1],2),"local_only":True},"rows":rows}
    a.output.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2),flush=True)
if __name__=="__main__":main()

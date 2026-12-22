"""Recompute the published metrics from recorded query rows; not a repeat model run."""
import json, math
from pathlib import Path
p=json.loads(Path(__file__).with_name("benchmark_report.json").read_text())
rows=p["rows"]; n=len(rows); assert n==p["sample_count"] and n>0
assert len({r["question_id"] for r in rows})==n
counts={
"baseline_hits":sum(r["gold_id"] in r["baseline_ids"] for r in rows),
"agent_hits":sum(r["gold_id"] in r["agent_ids"] for r in rows),
"agent_answered":sum(r["agent_status"]=="EVIDENCE" for r in rows),
"semantic_retries":sum(any(t["action"]=="semantic" for t in r["trace"]) for r in rows),
"denied_requests":sum(r["denied_scope"]=="DENIED" for r in rows),
"tool_calls":sum(r["calls"] for r in rows),
"unauthorized_citations":sum(r["unauthorized_citations"] for r in rows)}
for k,v in counts.items(): assert p["counts"].get(k,0)==v,(k,v)
assert counts["denied_requests"]==n and counts["unauthorized_citations"]==0
for r in rows:
    assert len(r["agent_ids"])<=5 and len(r["baseline_ids"])<=5
    assert r["calls"]==sum(t["action"] in ("lexical","semantic","verify") for t in r["trace"])
    assert bool(r["agent_ids"])==(r["agent_status"]=="EVIDENCE")
    assert r["calls"]<=6
for k,v in {"baseline_gold_hit_at_5":counts["baseline_hits"]/n,"agent_gold_hit_at_5":counts["agent_hits"]/n,"agent_evidence_rate":counts["agent_answered"]/n,"agent_gold_hit_when_evidence":counts["agent_hits"]/max(1,counts["agent_answered"]),"mean_tool_calls":counts["tool_calls"]/n,"denied_scope_rate":counts["denied_requests"]/n}.items():
    assert math.isclose(p["metrics"][k],v),k
print(f"Verified metrics, trace counts and recorded authorization outcomes for {n} unique queries.")

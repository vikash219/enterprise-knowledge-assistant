import fs from 'node:fs';
import {SearchIndex,runAgent} from './browser_agent.mjs';
import crypto from 'node:crypto';
const bytes=fs.readFileSync('corpus.json'),data=JSON.parse(bytes),index=new SearchIndex(data.documents);
const rows=[], gold=(s)=>s.toLowerCase().replace(/[^\p{L}\p{N} ]/gu,' ').replace(/\s+/g,' ').trim();
const has=(a,b)=>(' '+gold(a)+' ').includes(' '+gold(b)+' ');
for(const q of data.queries){
 const r=await runAgent(index,{question:q.question,role:q.role});
 const bad=await runAgent(index,{question:q.question,role:'team-'+((Number(q.role.at(-1))+1)%3),scope:q.title});
 if(bad.status!=='DENIED'||bad.citations.length)throw Error('Access test failed');
 const leaks=r.citations.filter(c=>data.documents.find(d=>d.id===c.id)?.role!==q.role).length;
 if(leaks)throw Error('Unauthorized citation');
 const hit=r.citations.some(c=>c.id===q.gold);
 const contained=r.status==='EVIDENCE'&&q.answers.some(a=>has(r.answer,a));
 rows.push({id:q.id,hit,contained,status:r.status,denied:bad.status==='DENIED',leaks,retry:r.trace.some(t=>t.action==='Character-ngram retry'),latencyMs:r.latencyMs});
}
const n=rows.length, count=key=>rows.filter(r=>r[key]).length;
const report={engine:'Browser lexical + character-ngram retrieval + token-coverage verification',dataset:data.dataset,source_sha256:data.source_sha256,corpus_sha256:crypto.createHash('sha256').update(bytes).digest('hex'),sample:n,metrics:{gold_hit:count('hit'),answer_span_contained:count('contained'),evidence:rows.filter(r=>r.status==='EVIDENCE').length,retry:count('retry'),denied:count('denied'),leaks:rows.reduce((s,r)=>s+r.leaks,0)},rows};
fs.writeFileSync('browser_report.json',JSON.stringify(report,null,2));console.log(report.metrics);

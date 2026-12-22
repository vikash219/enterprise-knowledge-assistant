import fs from 'node:fs';
import {pipeline,env} from '@huggingface/transformers';
import {loadPlanner,MODEL_ID,MODEL_REV} from './model_planner.mjs';
import {SearchIndex,runAgent} from './browser_agent.mjs';
import crypto from 'node:crypto';
const data=JSON.parse(fs.readFileSync('corpus.json')),index=new SearchIndex(data.documents);
const local=process.argv[2];if(local)env.allowRemoteModels=false;
const planner=await loadPlanner({pipeline,model:local||MODEL_ID,local:!!local,progress:p=>{if(p.status==='ready')console.log('Model ready')}});
const norm=s=>s.toLowerCase().replace(/[^\p{L}\p{N} ]/gu,' ').replace(/\s+/g,' ').trim();
const sample=data.queries.slice(0,12),rows=[];
for(const q of sample){const r=await runAgent(index,{question:q.question,role:q.role,planner});const hit=r.citations.some(c=>c.id===q.gold);const contains=q.answers.some(a=>(' '+norm(r.answer)+' ').includes(' '+norm(a)+' '));rows.push({id:q.id,decision:r.model?.decision||null,answerValidated:r.model?.answerValidated??null,answerMethod:r.model?.answerMethod??null,hit,answerSpanContained:r.status==='EVIDENCE'&&contains,status:r.status,trace:r.trace,latencyMs:r.latencyMs});console.log(q.id,r.model,r.status,hit,contains)}
const report={model:MODEL_ID,revision:MODEL_REV,quantization:'q8',localModelSha256:local?crypto.createHash('sha256').update(fs.readFileSync(local+'/onnx/model_quantized.onnx')).digest('hex'):null,sample:rows.length,protocol:'First 12 of fixed 240 answerable hash-sorted questions, browser-engine logic under Node CPU. Constrained A/B/C model logits select tool. Free text accepted only if exact source sentence substring; otherwise model selects an exact source sentence from constrained choices. Not a full benchmark.',metrics:{validDecisions:rows.filter(r=>['ANSWER','RETRY','ABSTAIN'].includes(r.decision)).length,validatedAnswers:rows.filter(r=>r.answerValidated).length,freeTextAccepted:rows.filter(r=>r.answerMethod==='free-text exact source extract').length,constrainedSelection:rows.filter(r=>r.answerMethod?.startsWith('constrained')).length,generatedAttempts:rows.filter(r=>r.answerValidated!==null).length,goldHit:rows.filter(r=>r.hit).length,answerSpanContained:rows.filter(r=>r.answerSpanContained).length},rows};fs.writeFileSync('model_report.json',JSON.stringify(report,null,2)); console.log(report.metrics);

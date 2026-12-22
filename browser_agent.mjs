/** Browser-safe public corpus retrieval. Role dropdown is a demonstration, not authentication. */
const stop=new Set("a an the this that with for to in of is are was were did does do and or what who how when where which why by as on from at it its".split(" "));
export const terms=s=>String(s).toLowerCase().match(/[\p{L}\p{N}]+/gu)?.filter(x=>!stop.has(x))||[];
const normalize=s=>terms(s).join(' ');
const trigrams=s=>new Set(Array.from({length:Math.max(0,s.length-2)},(_,i)=>s.slice(i,i+3)));
const intersect=(a,b)=>[...a].filter(x=>b.has(x)).length;
export class SearchIndex {
 constructor(documents){this.docs=documents.map(d=>{const tok=terms(d.title+' '+d.text), tf=new Map();for(const t of tok)tf.set(t,(tf.get(t)||0)+1);return {...d,tf,len:tok.length,grams:trigrams(normalize(d.title+' '+d.text))}})}
 authorized(role,scope){return this.docs.filter(d=>d.role===role&&(!scope||d.title===scope))}
 lexical(q,docs,k=8){const ts=[...new Set(terms(q))],av=docs.reduce((s,d)=>s+d.len,0)/Math.max(docs.length,1)||1,df=ts.map(t=>docs.filter(d=>d.tf.has(t)).length);
 return docs.map(d=>({doc:d,score:ts.reduce((s,t,i)=>{const f=d.tf.get(t)||0;return s+(f?Math.log(1+(docs.length-df[i]+.5)/(df[i]+.5))*f*2.2/(f+1.2*(.25+.75*d.len/av)):0)},0)})).filter(x=>x.score>0).sort((a,b)=>b.score-a.score||a.doc.id.localeCompare(b.doc.id)).slice(0,k)}
 retry(q,docs,k=8){const qg=trigrams(normalize(q));return docs.map(d=>({doc:d,score:intersect(qg,d.grams)/Math.max(1,Math.sqrt(qg.size*d.grams.size))})).filter(x=>x.score>0).sort((a,b)=>b.score-a.score||a.doc.id.localeCompare(b.doc.id)).slice(0,k)}
 verify(q,candidates){const qs=new Set(terms(q));return candidates.map(({doc})=>{const sentences=doc.text.match(/[^.!?]+(?:[.!?]+(?=\s|$)|$)/g)||[doc.text];const best=sentences.map(raw=>{const quote=raw.trim(),ts=new Set(terms(quote));const hits=intersect(qs,ts);return {quote,score:hits/Math.max(1,qs.size),hits}}).sort((a,b)=>b.score-a.score||b.hits-a.hits||a.quote.length-b.quote.length)[0];return {doc,...best}}).filter(x=>x.hits>0).sort((a,b)=>b.score-a.score||b.hits-a.hits||a.doc.id.localeCompare(b.doc.id))}
}
const safeCite=(x,role,scope)=>{if(x.doc.role!==role||(scope&&x.doc.title!==scope)||!x.doc.text.includes(x.quote))throw Error('Citation policy violation');return {id:x.doc.id,title:x.doc.title,quote:x.quote,passage:x.doc.text,sha256:x.doc.sha256,score:x.score}};
export async function runAgent(index,{question,role,scope='',planner=null,threshold=.45}){
 const trace=[], start=performance.now();const finish=(status,citations=[],answer='',model=null)=>({status,citations,answer,trace,model,latencyMs:Math.round(performance.now()-start)});
 if(typeof question!=='string'||!question.trim()||question.length>500)throw Error('Enter a question between 1 and 500 characters.');
 const docs=index.authorized(role,scope);trace.push({action:"Authorize",detail:docs.length+' permitted passages',state:docs.length?'ok':'denied'});
 if(!docs.length)return finish("DENIED",[],"This selected role cannot access the requested scope.");
 let candidates=index.lexical(question,docs);trace.push({action:"Lexical retrieval",detail:candidates.length+' candidates',state:'ok'});
 let ranked=index.verify(question,candidates);trace.push({action:"Verify evidence",detail:'Best token coverage '+Math.round((ranked[0]?.score||0)*100)+'%',state:'ok'});
 let choice=(ranked[0]?.score||0)<threshold?'RETRY':'ANSWER',model=null;
 if(planner){try{const result=await planner.plan({score:ranked[0]?.score||0,threshold,candidates:candidates.length});model={name:planner.name,decision:result};if(['RETRY','ANSWER','ABSTAIN'].includes(result)){choice=result;trace.push({action:'LLM planner',detail:result+' (bounded policy)',state:'ok'})}else{trace.push({action:'LLM planner',detail:'Invalid model decision; safe policy fallback',state:'warn'})}}catch(e){trace.push({action:'LLM planner',detail:'Model error; safe policy fallback',state:'warn'})}}
 if(choice==='RETRY'||(choice==='ANSWER'&&(ranked[0]?.score||0)<threshold)){let r=index.retry(question,docs);const seen=new Set(candidates.map(x=>x.doc.id));candidates=candidates.concat(r.filter(x=>!seen.has(x.doc.id)));trace.push({action:"Character-ngram retry",detail:candidates.length+' union candidates',state:'ok'});ranked=index.verify(question,candidates);trace.push({action:'Re-verify evidence',detail:'Best token coverage '+Math.round((ranked[0]?.score||0)*100)+'%',state:'ok'})}
 if(choice==='ABSTAIN'||!ranked.length||ranked[0].score<threshold){trace.push({action:'Abstain',detail:'No approved supporting evidence',state:'warn'});return finish('ABSTAIN',[],'I could not find sufficiently relevant evidence in the permitted documents.',model)}
 const citations=ranked.filter(x=>x.score>=threshold).slice(0,5).map(x=>safeCite(x,role,scope));let answer=citations[0].quote;
 if(planner?.answer){try{const output=await planner.answer(question,citations);const proposed=(typeof output==='string'?output:output.text).trim().replace(/^["“]|["”]$/g,'');const found=citations.find(c=>c.passage.includes(proposed));if(proposed.length>=3&&found&&proposed.length<=500){answer=proposed;trace.push({action:'LLM answer',detail:(output.method||'Exact source substring')+' · validated',state:'ok'});model={...model,answerValidated:true,answerMethod:output.method||'exact extract'}}else{trace.push({action:'LLM answer',detail:'Non-extractive output rejected; source sentence retained',state:'warn'});model={...model,answerValidated:false}}}catch{trace.push({action:'LLM answer',detail:'Model error; source sentence retained',state:'warn'});model={...model,answerValidated:false}}}
 trace.push({action:'Cite evidence',detail:citations.length+' authorized source passages',state:'ok'});return finish('EVIDENCE',citations,answer,model)
}

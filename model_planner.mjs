/** Real local model adapter: constrained tool decisions and source-span selection. */
export const MODEL_ID='HuggingFaceTB/SmolLM2-135M-Instruct';
export const MODEL_REV='12fd25f77366fa6b3b4b768ec3050bf629380bac';
export const ENGINE_VERSION='3.8.1';
export async function loadPlanner({pipeline,model=MODEL_ID,local=false,progress=()=>{}}){
 const generator=await pipeline('text-generation',model,{dtype:'q8',device:local?'cpu':'wasm',...(local?{}:{revision:MODEL_REV}),progress_callback:progress});
 const ask=async(prompt,max_new_tokens)=>{const res=await generator([{role:'user',content:prompt}],{do_sample:false,max_new_tokens,return_full_text:false});const val=res[0].generated_text;return typeof val==='string'?val.trim():val.at(-1)?.content?.trim()||''};
 const choose=async(instruction,options)=>{const t=generator.tokenizer;
 const prompt=t.apply_chat_template([{role:'user',content:instruction}],{tokenize:false,add_generation_prompt:true})+'The correct option is';
 const inputs=t(prompt,{add_special_tokens:false});const out=await generator.model(inputs),logits=out.logits.data,n=out.logits.dims.at(-1);
 return options.map((value,i)=>{const label=' '+String.fromCharCode(65+i),ids=t(label,{add_special_tokens:false}).input_ids.data;if(ids.length!==1)throw Error('Invalid option token');return {value,score:Number(logits[logits.length-n+Number(ids[0])])}}).sort((a,b)=>b.score-a.score)[0].value};
 return {name:MODEL_ID+' q8',async plan(s){return choose('Select a retrieval action. Evidence score '+s.score.toFixed(2)+', threshold '+s.threshold.toFixed(2)+'. A = ANSWER if sufficient; B = RETRY if weak; C = ABSTAIN if no evidence. Choose A, B or C.',['ANSWER','RETRY','ABSTAIN'])},
 async answer(question,citations){
   const raw=await ask('Question: '+question+'\nSource: '+citations[0].quote+'\nCopy the shortest exact answer from the source. No explanation. If unsupported reply UNKNOWN.',32);
   const candidate=raw.replace(/^Answer:\s*/i,'').split('\n')[0].trim().replace(/^["“]|["”]$/g,'');
   if(candidate.length>=3&&citations.some(c=>c.quote.includes(candidate)))return {text:candidate,method:'free-text exact source extract'};
   const quotes=citations.map(c=>c.quote);
   const selected=await choose('Choose the source sentence that best answers this question. Question: '+question+'\n'+quotes.map((q,i)=>String.fromCharCode(65+i)+': '+q).join('\n')+'\nChoose only the best option.',quotes);
   return {text:selected,method:'constrained source selection after free-text rejection'}
 }}
}

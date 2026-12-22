"""Permission-aware evidence agent with bounded, state-driven tool execution."""
from __future__ import annotations
import hashlib, json, math, re, argparse, urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from dataclasses import dataclass, asdict
import numpy as np
from tokenizers import Tokenizer
import onnxruntime as ort

TOKEN = re.compile(r"\b[\w'-]+\b")
STOP=set("a an the this that with for to in of is are was were did does do and or what who how when where which why".split())
def tokens(text): return [x.lower() for x in TOKEN.findall(text) if x.lower() not in STOP]
def digest(b): return hashlib.sha256(b).hexdigest()

@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    role: str
    @property
    def sha256(self): return digest(self.text.encode())

class Model:
    def __init__(self, path, max_length=192):
        path=Path(path)
        self.hashes={n:digest((path/n).read_bytes()) for n in ("model.onnx","tokenizer.json")}
        self.tok=Tokenizer.from_file(str(path/"tokenizer.json"))
        self.tok.enable_truncation(max_length=max_length)
        self.tok.enable_padding(pad_id=0,pad_token="[PAD]")
        opts=ort.SessionOptions(); opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path/"model.onnx"),sess_options=opts,providers=["CPUExecutionProvider"])
        self.inputs={x.name for x in self.session.get_inputs()}
    def batches(self,xs,bs=24):
        for i in range(0,len(xs),bs):
            enc=self.tok.encode_batch(xs[i:i+bs])
            arrays={k:np.array([getattr(x,attr) for x in enc],dtype=np.int64) for k,attr in [("input_ids","ids"),("attention_mask","attention_mask"),("token_type_ids","type_ids")]}
            yield self.session.run(None,{k:v for k,v in arrays.items() if k in self.inputs})[0],arrays["attention_mask"]
    def embed(self,xs):
        chunks=[]
        for out,mask in self.batches(xs):
            avg=(out*mask[:,:,None]).sum(1)/mask.sum(1)[:,None].clip(1)
            chunks.append(avg/np.linalg.norm(avg,axis=1,keepdims=True).clip(1e-12))
        return np.concatenate(chunks).astype(np.float32)
    def score(self,q,docs):
        out=[]
        for logits,_ in self.batches([(q,d) for d in docs]):out.extend(logits.reshape(-1).tolist())
        return out

class KnowledgeBase:
    """Role is trusted server-side context. Pre-filter before returning text or IDs."""
    def __init__(self,docs,embedder=None,reranker=None):
        self.docs={d.id:d for d in docs};self.embedder=embedder;self.reranker=reranker
        self.roles={d.role for d in docs};self.ids=sorted(self.docs)
        self.freq={id:Counter(tokens(self.docs[id].title+" "+self.docs[id].text)) for id in self.ids}
        self.avg=sum(sum(f.values()) for f in self.freq.values())/max(1,len(self.ids))
        self.df=Counter()
        for f in self.freq.values():self.df.update(f.keys())
        self.vectors=embedder.embed([self.docs[i].title+" "+self.docs[i].text for i in self.ids]) if embedder else None
    def allowed(self,role,id,scope=None):
        d=self.docs.get(id)
        return bool(d and role in self.roles and d.role==role and (scope is None or scope==d.title))
    def allowed_ids(self,role,scope=None):return [i for i in self.ids if self.allowed(role,i,scope)]
    def lexical(self,q,role,scope=None,k=8):
        allowed=self.allowed_ids(role,scope)
        # Compute document frequencies within the authorized corpus, not globally.
        df=Counter()
        for i in allowed:df.update(self.freq[i].keys())
        n=len(allowed); avg=sum(sum(self.freq[i].values()) for i in allowed)/max(n,1) or 1
        qt=set(tokens(q)); scores={}
        for i in allowed:
            f=self.freq[i]; length=sum(f.values())
            scores[i]=sum(math.log(1+(n-df[t]+.5)/(df[t]+.5))*f[t]*2.2/(f[t]+1.2*(.25+.75*length/avg)) for t in qt if f[t])
        return sorted((i for i in allowed if scores[i]>0),key=lambda i:(-scores[i],i))[:k]
    def semantic(self,q,role,scope=None,k=8):
        allowed=self.allowed_ids(role,scope)
        if not allowed or self.embedder is None:return []
        idx=[self.ids.index(i) for i in allowed]
        v=self.embedder.embed([q])[0]; scores=self.vectors[idx]@v
        return [allowed[x] for x in np.argsort(-scores,kind="stable")[:k]]
    def verify(self,q,role,ids,scope=None):
        ids=[i for i in dict.fromkeys(ids) if self.allowed(role,i,scope)]
        if not ids:return []
        if self.reranker:
            scores=self.reranker.score(q,[self.docs[i].title+" "+self.docs[i].text for i in ids])
        else:
            scores=[len(set(tokens(q)) & set(tokens(self.docs[i].text)))/max(1,len(set(tokens(q)))) for i in ids]
        return sorted(zip(ids,scores),key=lambda t:(-t[1],t[0]))
    def quote(self,role,id,scope=None):
        if not self.allowed(role,id,scope):raise PermissionError("denied")
        d=self.docs[id]
        return {"id":d.id,"title":d.title,"quote":d.text,"sha256":d.sha256}

class AdaptivePlanner:
    """Agent policy: choose tools based on observed retrieval/verification scores."""
    def decide(self,state):
        if not state["searched"]:return "lexical"
        if state["dirty"]:return "verify"
        best=state["ranked"][0][1] if state["ranked"] else -float("inf")
        if best<state["threshold"] and "semantic" not in state["searched"]:return "semantic"
        return "answer" if best>=state["threshold"] else "abstain"

class OllamaPlanner:
    """Optional model-directed tool selection. Loopback only; no source text sent.
    Model output is untrusted and still subject to all execution gates.
    """
    def __init__(self,model="qwen2.5:3b"):self.model=model
    def decide(self,state):
        # Supply scores and permitted operations only; no corpus content/roles.
        payload={"model":self.model,"stream":False,"format":"json","options":{"temperature":0},
                 "messages":[{"role":"system","content":"Select one tool: lexical, semantic, verify, answer, abstain. JSON only: action. Never answer without verified evidence. Use semantic retry if lexical evidence is weak."},
                             {"role":"user","content":json.dumps({"searched":state["searched"],"dirty":state["dirty"],"best_score":state["ranked"][0][1] if state["ranked"] else None,"threshold":state["threshold"],"steps_left":state["steps_left"]})}]}
        req=urllib.request.Request("http://127.0.0.1:11434/api/chat",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=30) as r:reply=json.load(r)
        return json.loads(reply["message"]["content"])["action"]

def run_agent(kb,q,role,scope=None,planner=None,threshold=0.0,max_steps=6):
    if not isinstance(q,str) or not q.strip() or len(q)>1000:raise ValueError("query must be 1–1000 characters")
    if not 1<=max_steps<=10:raise ValueError("max_steps must be 1–10")
    trace=[]
    if not kb.allowed_ids(role,scope):
        return {"status":"DENIED","citations":[],"trace":[{"action":"authorize","status":"denied"}],"tool_calls":0}
    trace.append({"action":"authorize","status":"allowed"})
    planner=planner or AdaptivePlanner(); candidates=[]; searched=[]; ranked=[]; dirty=False
    def finish(status,ids=()):
        return {"status":status,"citations":[kb.quote(role,i,scope) for i in ids],"trace":trace,"tool_calls":sum(x["action"] in ("lexical","semantic","verify") for x in trace)}
    for step in range(max_steps):
        state={"searched":searched.copy(),"dirty":dirty,"ranked":ranked.copy(),"threshold":threshold,"steps_left":max_steps-step}
        try:action=planner.decide(state)
        except Exception:
            trace.append({"action":"planner_error","status":"safe abstention"});return finish("ABSTAIN")
        if action in ("lexical","semantic") and action not in searched:
            items=getattr(kb,action)(q,role,scope,k=8)
            if any(not kb.allowed(role,i,scope) for i in items):raise RuntimeError("policy invariant violated")
            searched.append(action);candidates=list(dict.fromkeys(candidates+items));dirty=True
            trace.append({"action":action,"returned":len(items),"candidates":len(candidates)})
        elif action=="verify" and dirty:
            ranked=kb.verify(q,role,candidates,scope);dirty=False
            trace.append({"action":"verify","count":len(ranked),"best_score":round(ranked[0][1],4) if ranked else None})
        elif action=="answer" and not dirty and ranked and ranked[0][1]>=threshold:
            chosen=[i for i,s in ranked[:5] if s>=threshold]
            trace.append({"action":"answer","citations":len(chosen)});return finish("EVIDENCE",chosen)
        elif action=="abstain":
            trace.append({"action":"abstain","reason":"insufficient evidence or planner requested"});return finish("ABSTAIN")
        else:
            trace.append({"action":"policy_reject","reason":"invalid action or insufficient verified evidence"});return finish("ABSTAIN")
    trace.append({"action":"budget_exhausted"});return finish("ABSTAIN")

def load_squad(path):
    raw=Path(path).read_bytes(); data=json.loads(raw)["data"]; docs=[]; questions=[]
    for a in data:
        role="team-"+str(int(digest(a["title"].encode()),16)%3)
        for j,p in enumerate(a["paragraphs"]):
            id=digest((a["title"]+":"+str(j)).encode())[:16]
            docs.append(Document(id,a["title"],p["context"],role))
            for q in p["qas"]:
                questions.append({"id":q["id"],"question":q["question"],"gold":id,"role":role,"title":a["title"],"answerable":not q["is_impossible"]})
    return docs,questions,digest(raw)

def main():
    a=argparse.ArgumentParser();a.add_argument("dataset");a.add_argument("--embedding",required=True);a.add_argument("--reranker",required=True);a.add_argument("--role",required=True);a.add_argument("--scope");a.add_argument("--question",required=True);a.add_argument("--ollama-model");args=a.parse_args()
    docs,_,_=load_squad(args.dataset); kb=KnowledgeBase(docs,Model(args.embedding),Model(args.reranker))
    planner=OllamaPlanner(args.ollama_model) if args.ollama_model else None
    print(json.dumps(run_agent(kb,args.question,args.role,args.scope,planner),indent=2))
if __name__=="__main__":main()

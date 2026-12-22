"""Prepare a shareable real public corpus and fixed evaluation queries."""
from pathlib import Path
import json, argparse
from agent import load_squad,digest
p=argparse.ArgumentParser();p.add_argument("source");p.add_argument("--output",default="corpus.json");a=p.parse_args()
docs,questions,sha=load_squad(a.source)
source=json.loads(Path(a.source).read_text())["data"]
answers={q["id"]:[x["text"] for x in q["answers"]] for ar in source for para in ar["paragraphs"] for q in para["qas"]}
sample=sorted([q for q in questions if q["answerable"]],key=lambda q:digest(q["id"].encode()))[:240]
out={"dataset":"SQuAD 2.0 dev (Wikipedia passages)","license":"CC BY-SA 4.0","source":"https://rajpurkar.github.io/SQuAD-explorer/","source_sha256":sha,"documents":[dict(id=d.id,title=d.title,role=d.role,text=d.text,sha256=d.sha256) for d in docs],"queries":[dict(q,answers=answers[q["id"]]) for q in sample]}
Path(a.output).write_text(json.dumps(out,ensure_ascii=False,separators=(",",":")))
print(len(docs),len(sample),sha)

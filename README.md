# Enterprise Knowledge Assistant

**A permission-aware, evidence-first agent for enterprise knowledge retrieval.**

The agent chooses retrieval and verification tools from the current state, retries when initial evidence is weak, and returns source passages or abstains. It is designed for internal policy, technical documentation and knowledge-base assistants, where access boundaries matter as much as relevance.

[Interactive benchmark dashboard](https://vikash219.github.io/enterprise-knowledge-assistant/) · [Benchmark protocol](BENCHMARK.md) · [Raw results](benchmark_report.json)

## Measured results

Public SQuAD 2.0 development corpus: **1,204 passages**, **240 fixed answerable queries**. See the complete raw report and reproducible protocol above.

| Metric | Observed result |
|---|---:|
| Authorized BM25 gold passage hit@5 | 93.33% (224/240) |
| Adaptive agent gold passage hit@5 | 83.33% (200/240) |
| Agent evidence return rate | 85.00% (204/240) |
| Gold passage hit when evidence returned | 98.04% (200/204) |
| Semantic retries | 39/240 |
| Out-of-role scoped requests denied | 240/240 |
| Unauthorized citations observed | 0 |
| Median CPU response time (excluding indexing) | 1278.31 ms |

The baseline has higher overall coverage (93.33% versus 83.33%). The agent abstained on 36 queries and returned evidence on 204, of which 200 contained the gold paragraph. This is a coverage/selectivity trade-off, not a superiority claim. All 11 unit tests passed locally; independently reconciled all 240 recorded query rows. This measures gold passage retrieval, not answer correctness, and the access roles are synthetic.

## Architecture

~~~text
Query + trusted role
        |
   Authorization ---- denied ---> DENIED
        |
  Lexical retrieval
        |
  Neural verification <--- Semantic retry (weak evidence)
        |
   Evidence sufficient?
        | yes                      | no / budget exhausted
   Source passages + trace      ABSTAIN
~~~

- **Tool-using adaptive agent:** state-driven policy with bounded iterations, retrieval, retry, verification and terminal decisions.
- **Neural evidence ranking:** CPU MiniLM embeddings and cross-encoder relevance scoring.
- **Permission gate:** simulated article-based roles, enforced before candidate ranking, verification and citation.
- **Auditable evidence:** exact source passages, SHA-256 fingerprints and execution traces.
- **Optional LLM planner:** Ollama loopback integration selects tools from scores/state only; all model requests are validated by the executor. The published benchmark uses the deterministic adaptive planner, not this optional mode.

This is a standalone portfolio prototype, not a product from my employer. No proprietary documents, internal code or customer data are included.

## Quick start

Python 3.10+ and an x86-64 CPU with AVX2 are recommended. No API keys required.

~~~sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p models/embedding models/reranker
E=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41
R=https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a
curl -fL "$E/tokenizer.json" -o models/embedding/tokenizer.json
curl -fL "$E/onnx/model_quint8_avx2.onnx" -o models/embedding/model.onnx
curl -fL "$R/tokenizer.json" -o models/reranker/tokenizer.json
curl -fL "$R/onnx/model_quint8_avx2.onnx" -o models/reranker/model.onnx
curl -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -o squad-dev-v2.json
python benchmark.py squad-dev-v2.json --embedding models/embedding --reranker models/reranker
python -m unittest -v test_agent
python verify_report.py
~~~

To query manually, inspect the article-to-role assignment in `load_squad` and use the corresponding role:

~~~sh
python agent.py squad-dev-v2.json --embedding models/embedding --reranker models/reranker --role team-0 --question "What evidence does the article provide?"
~~~

Optional model planner: with an independently installed and running Ollama instance at localhost, append `--ollama-model qwen2.5:3b`. This mode is experimental and not included in the published run.

## Scope and limitations

The default planner is deterministic, not a generative LLM; it is an agentic control loop with real neural retrieval and verification. Returned text is a source passage, not a generated answer. Relevance logits are uncalibrated, and a positive score does not prove factual correctness. Simulated article-level roles test application invariants, not real-world identity, authorization or security certification. SQuAD is public Wikipedia text and not representative of all enterprise workloads. The static dashboard replays recorded traces, rather than running inference in the browser.

## Sources and license

Code: MIT. [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) is CC BY-SA 4.0; dataset downloaded separately. [Embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [reranker](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) distributed under their respective source licenses. Model files are not bundled.

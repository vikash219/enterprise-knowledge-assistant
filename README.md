# Enterprise Knowledge Assistant

**A permission-aware, evidence-first agent for enterprise knowledge retrieval.**

The agent chooses retrieval and verification tools from the current state, retries when initial evidence is weak, and returns source passages or abstains. It is designed for internal policy, technical documentation and knowledge-base assistants, where access boundaries matter as much as relevance.

[Live knowledge assistant](https://vikash219.github.io/enterprise-knowledge-assistant/) · [Benchmark dashboard](https://vikash219.github.io/enterprise-knowledge-assistant/benchmark.html) · [Benchmark protocol](BENCHMARK.md) · [Raw results](benchmark_report.json)

## Live application

Open the live assistant, choose a public-demo role and article scope, and ask a question. The default browser engine executes BM25-style lexical retrieval, token-coverage verification, bounded character-ngram retry and exact evidence citation. All computation is local to the browser. The optional SmolLM2 q8 mode downloads the model once (~137 MB) and runs constrained tool selection plus guarded answer extraction using Transformers.js 3.8.1. Free-text generation is attempted; only source-exact text can be accepted; otherwise the model chooses an exact source sentence. This is extractive, not a claim of reliable free-form generation. No paid API key.

Use the **Knowledge base** tab to browse 35 public articles and the **Evaluation lab** to inspect recorded results separately. The original neural pipeline is also accessible from the local FastAPI app (below).

### Browser & LLM evaluated results

| Run | Observed result |
|---|---:|
| Browser engine — same 240 fixed questions | 165/240 gold passage hit (68.75%) |
| Browser extractive sentence contains a gold answer span | 137/240 (57.08%) |
| Browser evidence responses / retries | 180/240 / 60/240 |
| Browser scoped wrong-role denials / unauthorized citations | 240/240 / 0 |
| SmolLM2 constrained tool decisions (12-query CPU smoke benchmark) | 12/12 valid |
| LLM evidence responses / gold passage hits | 5/12 / 5/12 |
| LLM free-text attempts accepted / source selections validated | 0/5 / 5/5 |
| LLM selected answer contains gold answer span | 3/12 |

The model experiment reveals the small model's limitations, not a superiority claim: seven queries abstained, no free-text response was accepted, and three of twelve responses contained a gold answer span. The constrained fallback preserves provenance but does not ensure correctness. See [browser report](browser_report.json), [LLM report](model_report.json), and [initial free-text experiment](model_freeform_report.json). All three evaluations are separate and should not be conflated.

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

The default planner is deterministic, not a generative LLM; it is an agentic control loop with real neural retrieval and verification. Returned text is a source passage, not a generated answer. Relevance logits are uncalibrated, and a positive score does not prove factual correctness. Simulated article-level roles test application invariants, not real-world identity, authorization or security certification. SQuAD is public Wikipedia text and not representative of all enterprise workloads. The evaluation dashboard replays recorded traces; the separate live assistant executes real query-time browser retrieval.

## Sources and license

Code: MIT. [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) is CC BY-SA 4.0; the transformed public corpus is included with attribution in DATA_LICENSE.md; the original JSON can be downloaded separately. [Embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [reranker](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) distributed under their respective source licenses. Model files are not bundled.

## Run the full application locally

After the model/data downloads above:

~~~sh
python server.py squad-dev-v2.json --embedding models/embedding --reranker models/reranker
# Open http://127.0.0.1:8000 and select Local API · neural retrieval
~~~

The FastAPI service exposes POST /api/ask and GET /api/health. It binds only to localhost and uses simulated role selection. GitHub Pages serves the browser inference application, not this Python API. To run the browser engine locally without neural models, use `python -m http.server 8000 --bind 127.0.0.1`.

~~~sh
node --test browser_agent.test.mjs
node browser_benchmark.mjs
node verify_browser_report.mjs
python -m unittest -v test_agent test_server
python verify_report.py
npm install
npm run model:benchmark
~~~

To regenerate the packaged data: `python prepare_data.py squad-dev-v2.json`. The LLM benchmark uses the specified pinned Hugging Face model revision (model hash in report); on a local downloaded model folder pass the folder path to `node model_benchmark.mjs`. Model weights are intentionally not committed. 

### Source layout

- `index.html`, `app.css`, `app.mjs`: responsive live assistant UI
- `browser_agent.mjs`, `model_planner.mjs`: browser inference and local LLM
- `agent.py`, `server.py`: Python neural agent and local service
- `prepare_data.py`, `corpus.json`, `DATA_LICENSE.md`: provenance and corpus
- `benchmark.html`, benchmark scripts, JSON reports, test files: evaluation and verification

**Security boundary:** All browser corpus data is public and downloadable. Demo roles do not secure real confidential content. A real deployment requires identity authentication, trusted server-side authorization and tenant isolation, production monitoring and calibrated evaluation.

## Reproducible local LLM pilot

[Benchmark v2 — public data, model hash, runnable code, and actual results](benchmark_v2/README.md). 6 inference cases: LLM 0.00% exact match; 12.13% mean token F1. Experimental evidence only; existing benchmark results and application behavior are unchanged.

### Second local model

Qwen2.5-1.5B-Instruct: 6 matched public-data pilot cases, exact match 50.00%, mean token F1 56.25%. Source reconstruction verified; a larger-scale shadow evaluation is reported below. [Results and reproducibility instructions](benchmark_v2/README.md).

## Verified larger-scale Qwen shadow benchmark (2026-12-23)

The [GitHub Actions run](https://github.com/vikash219/rag-reliability-lab/actions/runs/51347900785) completed successfully. The 4 logs contained compressed report blocks; their uncompressed bytes matched the SHA-256 values printed by CI. The combined evaluation contains 240 distinct row IDs (no overlap between shards). Metrics were pooled across rows, not averaged across shard-level macro F1 values. The Qwen2.5-1.5B-Instruct model SHA-256 is `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`. This is a separate experimental shadow evaluation, not a change to the application default or a production certification.

| Metric | Qwen 1.5B |
|---|---:|
| Exact match | 32.50% |
| Mean token F1 | 50.10% |
| Literal source rate | 56.25% |
| Gated exact match | 30.42% |
| Gated mean token F1 | 40.06% |
| Gold context hit rate | 77.92% |

240 SQuAD answerable rows per project. The shared RAG/Enterprise workflow evaluated 480 rows using 260 actual calls, reusing 220 identical prompts within shards. These are not 480 independent inference calls. Literal-source gating does not establish semantic correctness. The result supports improving the model and retrieval rather than claiming production-grade answers.

### Report integrity

| GitHub job | Uncompressed report SHA-256 |
|---|---|
| [158635636695](https://github.com/vikash219/rag-reliability-lab/actions/runs/51347900785/job/158635636695) | `b434ab8933e58291fab73b29675fa1b0c77afc4e2953dd9411ad1ae65bfc4825` |
| [158635637286](https://github.com/vikash219/rag-reliability-lab/actions/runs/51347900785/job/158635637286) | `b0f2116aceb47592ad096a14c0437be518d9ed07853c1ceb30f729a0669bd2c5` |
| [158635637315](https://github.com/vikash219/rag-reliability-lab/actions/runs/51347900785/job/158635637315) | `e8b906f229c73ee762f7507a0c88e036e476eaaf500f1b11b2673747d6610d31` |
| [158635637335](https://github.com/vikash219/rag-reliability-lab/actions/runs/51347900785/job/158635637335) | `11eaf16bc43a56c9fd7dbb83d1a746813bb3690f51ac470cfad4481f7f43e678` |

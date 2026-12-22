# Enterprise Knowledge Assistant

**A permission-aware, evidence-first agent for enterprise knowledge retrieval.**

The agent chooses retrieval and verification tools from the current state, retries when initial evidence is weak, and returns source passages or abstains. It is designed for internal policy, technical documentation and knowledge-base assistants, where access boundaries matter as much as relevance.

[Interactive benchmark dashboard](https://vikash219.github.io/enterprise-knowledge-assistant/) · [Benchmark protocol](BENCHMARK.md) · [Raw results](benchmark_report.json)

## Architecture

~~~mermaid
flowchart TD
    A[Query + trusted role] --> B{Authorized scope?}
    B -->|No| X[Denied]
    B -->|Yes| L[Lexical search]
    L --> V[Neural evidence verification]
    V --> D{Evidence sufficient?}
    D -->|Yes| E[Exact source citations + trace]
    D -->|No, retry available| S[Semantic search]
    S --> V
    D -->|No, budget exhausted| Y[Abstain]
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

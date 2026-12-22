# Benchmark protocol

**Public data:** original SQuAD 2.0 development JSON (35 Wikipedia articles, CC BY-SA 4.0). Dataset SHA-256 and model hashes in the report.

**Fixed sample:** the first 240 answerable questions sorted by SHA-256 of question ID; no random resampling or selection by retrieval result. All 1,204 paragraphs are indexed. Each article is assigned a simulated role by SHA-256(title) modulo 3; the original source article determines the legitimate role for a question.

**Baseline:** BM25 on authorized paragraphs, top five.
**Agent:** lexical top eight, cross-encoder relevance verification, semantic top-eight retry if the best logit is below zero; union candidates, verify again, evidence or abstain. Maximum six agent decisions. Up to five citations with nonnegative relevance logits.

**Primary metric:** fraction of sample questions whose original answer-containing paragraph appears among returned citations (gold passage hit@5). This is not generated-answer accuracy. The baseline has a different candidate budget from the agent; results reflect the whole pipeline, not an isolated benefit of agentic control. 
**Security simulation:** per question, invoke the agent as a different role with an explicit scope targeting the original article. Expected: DENIED, zero retrieval tools and zero citations. Every returned citation is checked against its permitted role, exact source text and SHA-256 fingerprint. These are controlled scenarios, not adversarial red-team coverage.
**Latency:** local CPU measurements, after indexing; not a production SLA. 
**Excluded:** questions marked impossible in SQuAD are impossible relative to their original paragraph, not necessarily relative to the full corpus. Consequently no global no-answer accuracy, hallucination rate or answer correctness claim is made.

No model training or threshold tuning on the evaluated sample. The zero logit cutoff is a heuristic. `verify_report.py` checks the saved per-query counts and metrics; full model reproduction requires downloading the exact data and model revisions described in README.

## Observed results

The baseline found the gold passage for 224/240 queries (93.33%). The adaptive agent found it for 200/240 (83.33%), returned evidence for 204/240 (85%), and abstained for the other 36. Conditional gold hit was 200/204 (98.04%); 39 semantic retries occurred. All 240 explicit wrong-role scoped requests were denied and no unauthorized citation was observed. Median baseline latency was 11.99 ms versus 1278.31 ms for the agent. The more selective policy reduces coverage and incurs substantial compute overhead. It is not a superior retrieval system on this metric. Model and dataset hashes are recorded; query-level metrics were reconciled independently of the inference loop.

## Live browser and local LLM evaluation
The browser engine uses lexical BM25-style ranking, character-ngram retry and sentence token coverage with threshold 0.45 (not the Python neural pipeline). Using the same 240 questions without explicit correct-article scope, 165 gold hits, 137 source-sentence answers containing at least one normalized gold span, 180 evidence responses, 60 retries, 240 denied scoped requests and 0 unauthorized citations. Gold span containment is not exact-match answer accuracy. Report rows and corpus fingerprints are independently reconciled.

SmolLM2-135M-Instruct q8 model uses constrained next-token A/B/C logits for tool actions and attempts free-text generation followed by exact-source sentence selection. Local Node CPU experiment on the first 12 fixed questions: 12 valid tool decisions, 5 evidence responses, 5 gold passage hits, 0/5 accepted free-text proposals, 5/5 exact-source constrained selections, 3/12 source answers with a gold span. The preceding free-form-only experiment is retained. None of these results establishes semantic faithfulness or production quality. Model weights are downloaded separately from the pinned revision; hashes recorded.

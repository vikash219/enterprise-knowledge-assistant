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

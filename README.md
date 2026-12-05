# Cost-Aware FinOps & Support Triage Agent

A production-style AI support and FinOps triage agent built with **Semantic Auto-Routing**, **Langfuse LLMOps**, and **DeepEval CI/CD Evaluations**. 

Instead of routing every user query to an expensive reasoning model, incoming requests pass through a local CPU embedding router (`BAAI/bge-small-en-v1.5`) that dispatches queries to the cheapest capable execution tier while enforcing automated tool-correctness and anti-hallucination guardrails.

## Architecture

```text
User Query
   │
   ▼
[Local FastEmbed Semantic Router (<15ms, $0)]
   ├──► Off-Topic / Jailbreak ──► Deterministic Guardrail ($0.00)
   ├──► Simple Policy FAQ     ──► Gemini 3.5 Flash-Lite ($0.000066/req)
   └──► Complex Order Inquiry ──► Gemini 3.5 Flash + SQLite Tool Calling ($0.0015/req)
                                        │
                                        ▼
                       [Langfuse LLMOps Tracing + DeepEval CI Gate]
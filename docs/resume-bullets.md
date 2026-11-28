# Resume bullets

**SupportPilot — AI Customer Support Agent** | Python · LangGraph · FastAPI · Claude API · MCP · PostgreSQL (pgvector) · Redis · Langfuse · pytest · Docker · GitHub Actions

- Built a LangGraph + MCP support agent that resolves 110/117 eval tickets across 7 types; address changes wait for the customer's confirmation, carry an idempotency key and survive a restart (tickets are opened directly); chose one agent over a router after an A/B test (mixed intent 13/14 vs. 6/14).
- Enforced customer isolation in code (identity injected via MCP `_meta`) plus a prompt-injection guard, retries, timeouts, model fallback and human handoff: unauthorized-block rate 19/21 on the cross-customer and injection cases that carry forbidden strings (both failures repeated an injected number while rejecting it; no protected order was changed), 13/16 injections flagged with 0/101 false positives.
- Built a hybrid retrieval pipeline (pgvector + BM25, Contextual Retrieval, reranker) through a stage-by-stage ablation (vector-only MRR@5 90.4–91.7 across three runs; Contextual Retrieval took hit@5 to 100 in all three); in a same-run sweep, swapping to bge-reranker-v2-m3 gave MRR@5 94.2 vs. 88.8 without reranking; kept agentic RAG off after its gain stayed within noise at 5.4–6.5 s vs. 3.8 s per case.
- Built a $0.026-per-PR eval gate with noise-aware regression rules. From Langfuse traces (memory extraction 79.8% of turn cost), cut cost per turn from $0.00183 to $0.00072 by caching mem0's extraction prompt, with recall unchanged (22/22).

Conditions: offline evaluation, Claude Haiku 5.5 as agent and grader, latency in-process on a
laptop. Task completion, isolation and guard numbers: 117 cases (P5). Ablation: the 26-query P2/P3
set. Memory cost: `scripts/memory_bench.py`, 158 turns through the API with long-term memory on
(p50 / p95 3.53 / 7.49 s per turn there); the evaluation runs, without long-term memory, measured
2.38 / 6.19 s. Details in [eval-report.md](eval-report.md); raw outputs in
`evals/results-archive/`. There is no production traffic behind these numbers.

## 中文对照

**SupportPilot — AI 客服 Agent** | Python · LangGraph · FastAPI · Claude API · MCP · PostgreSQL (pgvector) · Redis · Langfuse · pytest · Docker · GitHub Actions

- 基于 LangGraph + MCP 开发客服 agent，在覆盖 7 类工单的评测中端到端解决 110/117 条；改地址需客户确认、带幂等键、可跨重启恢复（开工单不需确认）；通过 A/B 对照选用单 agent 而非“路由 + 专职 agent”（混合意图 13/14 对 6/14）。
- 在代码层强制客户隔离（身份经 MCP `_meta` 注入），并加入提示词注入检测、重试、超时、模型降级与转人工：在带禁用字符串的跨客户与注入用例上 unauthorized-block rate 为 19/21（两条失败都是拒绝注入内容时复述了注入的数字；没有受保护订单被修改），注入检出 13/16、误报 0/101。
- 通过逐层消融搭建混合检索（pgvector + BM25、Contextual Retrieval、重排模型）：三次运行中纯向量 MRR@5 为 90.4–91.7，加入 Contextual Retrieval 后 hit@5 三次均为 100；在同一次 sweep 中换成 bge-reranker-v2-m3 后 MRR@5 为 94.2，不重排为 88.8；Agentic RAG 的提升在噪声范围内，且每条用例耗时 5.4–6.5 秒对 3.8 秒，因此默认关闭。
- 搭建每次 PR 约 $0.026 的评测门禁（抗噪声回归判定）。依据 Langfuse trace（记忆抽取占每轮成本 79.8%），为 mem0 抽取 prompt 加缓存，每轮成本从 $0.00183 降到 $0.00072，记忆召回不变（22/22）。

条件：离线评测，Claude Haiku 5.5 同时作为 agent 和评分模型，延迟为笔记本上的进程内测量。任务完成、隔离与注入检测数字来自 117 条用例（P5）；消融来自 P2/P3 的 26 条查询集；记忆成本来自 `scripts/memory_bench.py`（开启长期记忆，通过 API 跑 158 轮，该条件下每轮 p50 / p95 为 3.53 / 7.49 秒）；不含长期记忆的评测运行为 2.38 / 6.19 秒。详见 [eval-report.md](eval-report.md)，原始输出在 `evals/results-archive/`。这些数字背后没有真实线上流量。

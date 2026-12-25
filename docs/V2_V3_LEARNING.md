# PaperMind V2 与 V3 学习指南

| 主题 | V2 | V3 |
| --- | --- | --- |
| 连续提问 | 从前轮标题解析指代，保留原问 | 继续沿用改写，复杂问题可分为限定论文的子问题 |
| 检索 | BGE-M3 与 BM25，经 RRF、父子恢复和重排序 | 聚合多路候选，保留原问题高排名证据，必要时补检 |
| 引用 | 校验编号并将其映射回页码和原文 | 检查引文短句出现位置并核验主张的语义支持 |
| 运行代价 | 每个问题固定检索流程 | 查询、请求、时间和 Token 预算，过程可在 Web 中回看 |

## 核心源码阅读路线

1. [pipeline.py](../papermind/pipeline.py#L30) 的 `chunk_pages` 接收页级文本与 tokenizer，返回保存页码和字节范围的重叠 Chunk。读完可解释为什么 PDF 原件与候选引用能互相定位。
2. [embedding.py](../papermind/embedding.py#L41) 的 `DenseEncoder.encode` 将 Token ID 批量变为 L2 归一化向量。关联 [library.py](../papermind/library.py) 的 SQLite 提交，查看向量和两路索引如何保持一致。
3. [v2/core.py](../v2/core.py) 的 `rank_hits` 接收问题和索引，调用 RRF、Cross-Encoder，再按父 Chunk 去重。观察同一句话为什么可能在小片段中排得更高。
4. [v3/adaptive.py](../v3/adaptive.py) 的 `plan_queries` 接收原问、可定位论文和预算，返回检索计划。沿着 `ask` 查看首轮、覆盖检查和一次补检的状态转换。
5. [v3/adaptive.py](../v3/adaptive.py) 的 `verify_answer` 接收答案和来源，返回逐主张的支持校验。结合 [v3/provider.py](../v3/provider.py) 的预算和失败分支，从 Trace 区分检索缺口、语义不支持和 API 故障。

## 用失败题练习

LoRA 合并公式与 RAG Table 7 的数值都已进入索引。遇到漏答时，先核对是否召回，再核对候选排名、最终上下文和语义检查。对跨论文题，同一片段存在于资料库并不足以保证进入前五。先定位故障层，才知道应该优化排名、分解还是生成流程。

[V2 学习原稿](V2_LEARNING.md) · [V3 架构](V3_ARCHITECTURE.md)

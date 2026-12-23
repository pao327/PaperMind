# 五个核心函数

| 函数 | 输入 | 输出 | 学习重点 |
| --- | --- | --- | --- |
| [chunk_pages](../papermind/pipeline.py#L30) | 按页文本、tokenizer、窗口 512 与重叠 64 | 带 Token、字节范围和页码的 Chunk 列表 | 从 Token 窗口回到原始 UTF-8 字节，理解跨页引用为什么能定位。 |
| [DenseEncoder.encode](../papermind/embedding.py#L41) | 每条文本的 Token ID、batch_size | FP32、L2 归一化的向量矩阵 | 批内补齐、CLS 池化、GPU 推理与余弦相似度的关系。 |
| [hybrid_search](../papermind/library.py#L260) | 问题、编码器、可选重排序器、当前范围的两路索引和映射 | 排序后的 Top-K Chunk | 追踪 Dense/BM25 到 RRF，观察排名如何替代不可直接比较的原始分数。 |
| [CrossEncoder.rerank](../papermind/reranker.py#L65) | 问题、RRF 候选、输出条数 | 按 cross-encoder logit 排序的 Chunk | 成对输入如何给每个候选计算相关性，以及原排名和截断记录如何保留。 |
| [stage51.ask](../papermind/stage51.py#L28) | 问题、知识库、模型、可选论文 ID 与 DeepSeek 客户端 | 答案、状态、原文来源、引用和耗时用量 | 从本地证据构造 Prompt，校验引用编号，并处理无证据结果。 |

导入调用链从 `Library.import_pdf` 进入页解析、`chunk_pages` 和 `DenseEncoder.encode`，随后提交 SQLite 与两路索引。问答调用链从 Streamlit 进入 `stage51.ask`，再经 `hybrid_search` 调用 Dense 编码和可选的 `CrossEncoder.rerank`，最终调用生成接口和引用校验。可以用同一条问题分别走两种检索模式，逐层查看候选顺序。

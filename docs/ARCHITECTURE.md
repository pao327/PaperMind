# PaperMind 架构

```mermaid
flowchart LR
    UI[Streamlit 工作台]
    PDF[本地 PDF]
    Parse[PyMuPDF 页级解析]
    Chunk[cl100k_base 分块]
    Embed[BGE-M3 Dense Encoder]
    SQLite[(SQLite 原件 页文本 Chunk 向量及索引)]
    Dense[FAISS Dense Top-20]
    BM25[BM25 Top-20]
    RRF[RRF 融合 Top-20]
    Cross[BGE Cross-Encoder]
    Context[Top-5 原文和来源]
    DeepSeek[DeepSeek]
    Cite[引用编号验证]
    PDF --> Parse --> Chunk --> Embed
    Chunk --> SQLite
    Embed --> SQLite
    UI -->|选择单篇或全库| Dense
    UI --> BM25
    UI -->|原件与页码| SQLite
    SQLite --> Dense
    SQLite --> BM25
    Dense --> RRF
    BM25 --> RRF
    RRF --> Cross --> Context
    RRF -->|快速 Hybrid| Context
    Context --> DeepSeek --> Cite --> UI
```

导入时以 PDF SHA-256 去重，按页保存原文与字节范围。SQLite 把文档、Chunk、向量、FAISS 与 BM25 更新放进同一个事务。全库查询载入已保存索引，单篇查询先限定索引范围。文档证据与答案的引用编号通过同一份来源列表连接。

# PaperMind

本地论文 RAG 工作台。上传 PDF，可在单篇或全库提问，展开原文证据并跳转到对应 PDF 页。检索使用 BM25 与 BGE-M3 的 RRF 融合，默认由 Cross-Encoder 重排序。界面支持切换快速 Hybrid，并显示检索延迟、生成延迟与 Token 用量。

![PaperMind 工作台实测截图](docs/screenshots/papermind-workbench.png)

## 实验

同一开发集包含 24 道题，其中 20 道库内题用于计算检索指标。延迟来自 RTX 5060 Laptop GPU 的同会话实验。

| 方案 | Recall@5 | MRR@5 | NDCG@5 | Evidence Recall@5 | 检索中位数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 0.7750 | 0.5833 | 0.6235 | 0.7750 | 13.67 ms |
| BM25 | 0.8500 | 0.8000 | 0.8051 | 0.8500 | 0.16 ms |
| Hybrid | 0.8500 | 0.7375 | 0.7632 | 0.8500 | 13.85 ms |
| Hybrid + Reranker | 1.0000 | 0.9167 | 0.9381 | 1.0000 | 634.51 ms |

V1.0 另以未参与开发评测的 LoRA 论文执行 6 道真实问答。4 道完整作答，1 道跨段综合题部分作答，1 道库外题拒答。本机 41 项回归通过。浏览器验收覆盖上传、去重、证据跳页、删除和重启恢复。[系统架构](docs/ARCHITECTURE.md) · [核心函数阅读指南](docs/CORE_READING.md)

## Windows 启动

使用 Python 3.12 配置项目环境。下面的 PyTorch 命令对应 CUDA 12.8，可按机器选择官方 CPU 或 GPU wheel。

```powershell
python -m venv .venv-embedding
$py = '.\.venv-embedding\Scripts\python.exe'
& $py -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt -r requirements-embedding.txt -r requirements-rag.txt -r requirements-web.txt
$hf = '.\.venv-embedding\Scripts\hf.exe'
& $hf download BAAI/bge-m3 config.json pytorch_model.bin tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model --revision 5617a9f61b028005a4858fdac845db406aefb181 --local-dir models/bge-m3/5617a9f61b028005a4858fdac845db406aefb181
& $hf download BAAI/bge-reranker-v2-m3 config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e --local-dir models/bge-reranker-v2-m3/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e
.\start-web.cmd
```

打开 [127.0.0.1:8501](http://127.0.0.1:8501)，上传带文字层的 PDF，导入后在左侧配置 DeepSeek API Key。应用在本机保存论文、向量和索引。使用生成时，问题及召回片段会发送给 DeepSeek。

```powershell
foreach ($suite in 'tests_hybrid','tests_kb','tests_rag','tests_reranker') {
    & $py -B -m unittest discover -s $suite -v
}
```

# PaperMind V3.0

本地多论文 RAG 工作台。导入带文字层的 PDF 后，可按论文或全库提问，查看引用原文并跳转到对应 PDF 页。默认使用 **V2 Hybrid + Reranker**，可切换 **V3 Adaptive RAG 实验模式**，查看查询分解、重排序、证据检查和预算轨迹。

![PaperMind 实际工作台](docs/screenshots/papermind-workbench.png)

## 实验结果

7 道固定独立题的真实 DeepSeek 对照，含 6 道库内题。

| 指标 | V1 | V2 | V3 |
| --- | ---: | ---: | ---: |
| 金标证据命中 | 7/9 | 7/9 | 8/9 |
| 完整且通过统一语义核验 | 3/6 | 3/6 | 2/6 |
| 端到端中位耗时 | 1.26 s | 1.07 s | 3.82 s |
| 运行 Token | 21,747 | 23,026 | 81,511 |

V3 召回更多金标证据，同时完整答复减少，延迟和用量增加，因此发布版以 V2 为默认。54 项自动化和回归测试通过，Edge 实测通过 V2 默认、V3 真实问答、引用跳页与刷新恢复。[架构](docs/V3_ARCHITECTURE.md) · [学习指南](docs/V2_V3_LEARNING.md) · [V3 实际追踪截图](docs/screenshots/papermind-v3-trace.png)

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
.\start-web-v3.cmd
```

打开 [127.0.0.1:8503](http://127.0.0.1:8503)，上传带文字层的 PDF，导入后在左侧 DeepSeek 设置填写自己的 API Key。PDF 导入和本地索引无需密钥，生成问答使用该密钥。新下载的工作台从空知识库开始。应用在本机保存论文、向量和索引。使用生成时，问题及召回片段会发送给 DeepSeek。

```powershell
foreach ($suite in 'tests_v3','tests_hybrid','tests_kb','tests_rag','tests_reranker') {
    & $py -B -m unittest discover -s $suite -v
}
```

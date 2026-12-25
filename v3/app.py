"""Local Streamlit workbench for PaperMind V3."""

from contextlib import closing
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from threading import RLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "data/cache/tiktoken"))

import pymupdf
import streamlit as st
from streamlit_pdf import pdf_viewer
import torch

from papermind.embedding import DenseEncoder, MODEL_REVISION
from papermind.library import Library
from papermind.rag import DeepSeek
from papermind.reranker import CrossEncoder, REVISION
from papermind.stage51 import DEFAULT_DB
from v2.chat import ChatStore
from v2.core import ask, prune_children
from v2.structure import inspect_page
from v3.adaptive import ask as adaptive_ask
from v3.provider import Provider


st.set_page_config(page_title="PaperMind V3 · 论文工作台", layout="wide")
st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#f7f8f5}
[data-testid="stSidebar"]{background:#edf2ee;border-right:1px solid #dbe4de}
[data-testid="stAppDeployButton"]{display:none}
[data-testid="stMainBlockContainer"]{max-width:1500px;padding-top:2.2rem}
[data-testid="stChatMessage"]{background:#fff;border:1px solid #e1e8e2;border-radius:14px}
h1,h2,h3{color:#153e32}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def inference_lock():
    return RLock()


@st.cache_resource
def encoder_for(device):
    return DenseEncoder(ROOT / "models/bge-m3" / MODEL_REVISION, torch.device(device))


@st.cache_resource
def reranker_for(device):
    return CrossEncoder(ROOT / "models/bge-reranker-v2-m3" / REVISION, torch.device(device))


def device():
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def open_library():
    explicit = os.environ.get("PAPERMIND_V3_DB")
    path = Path(explicit) if explicit else ROOT / "data/kb/library-v3.sqlite3"
    v2_path = ROOT / "data/kb/library-v2.sqlite3"
    seed = v2_path if v2_path.exists() else DEFAULT_DB
    if path.resolve() in {DEFAULT_DB.resolve(), v2_path.resolve()}:
        raise ValueError("V3 requires its own knowledge library.")
    if not explicit and not path.exists() and seed.exists():
        with inference_lock():
            if not path.exists():
                temporary = path.with_suffix(".initializing.sqlite3")
                with closing(sqlite3.connect(seed.resolve().as_uri()+"?mode=ro", uri=True)) as src:
                    with closing(sqlite3.connect(temporary)) as dst:
                        src.backup(dst)
                temporary.replace(path)
    return Library(path)


def open_pdf(did, page=1):
    st.session_state.pdf_id = did
    st.session_state.pdf_page = page


def client_for():
    key = st.session_state.get("key", "").strip() or os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return None
    return DeepSeek(key, os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
                    os.getenv("DEEPSEEK_MODEL") or "deepseek-v4-flash")


def import_pdf(library, upload):
    name = Path(upload.name.replace("\\", "/")).name
    data = upload.getvalue()
    if library.contains(sha256(data).hexdigest()):
        st.warning("重复导入：文件已存在。")
        return
    bar = st.progress(10, text="准备 PDF")
    with TemporaryDirectory() as folder:
        path = Path(folder) / name
        path.write_bytes(data)
        with inference_lock():
            row = library.import_pdf(path, encoder_for(device()), source=f"local-pdf:{name}",
                                     progress=lambda n, label: bar.progress(n, text=label))
    if row["status"] != "imported":
        st.warning("重复导入：文件已存在。")
        return
    st.session_state.notice = f'已导入 {row["title"]} · {row["pages"]} 页'
    st.session_state.upload_version += 1
    open_pdf(row["document_id"])
    st.rerun()


def sidebar(library, store, names):
    with st.sidebar:
        st.title("PaperMind V3")
        if st.button("新对话", width="stretch"):
            st.session_state.thread = store.create()
            st.rerun()
        threads = dict(store.list())
        if not threads or st.session_state.get("thread") not in threads:
            st.session_state.thread = next(iter(threads), None) or store.create()
            threads = dict(store.list())
        thread = st.selectbox("历史会话", list(threads), key="thread", format_func=threads.__getitem__)
        with st.popover("管理会话"):
            if st.button("删除当前会话"):
                store.delete(thread)
                st.rerun()
        st.divider()
        st.subheader("论文库")
        st.caption(f"{len(names)} 篇论文")
        upload = st.file_uploader("上传 PDF", type="pdf", key=f'upload_{st.session_state.upload_version}')
        if st.button("导入论文", type="primary", disabled=upload is None):
            try:
                import_pdf(library, upload)
            except (OSError, RuntimeError, ValueError, sqlite3.Error):
                st.error("无法导入 PDF。请检查文件文字层、数据库和本地模型。")
        if note := st.session_state.pop("notice", None):
            st.success(note)
        for did, info in names.items():
            st.button(info["title"], key=f"open_{did}", width="stretch", on_click=open_pdf, args=(did,))
        if names:
            with st.popover("管理论文"):
                paper = st.selectbox("选择论文", list(names), format_func=lambda key: names[key]["title"])
                confirm = st.checkbox("确认删除选中的论文", key=f"delete_confirm_{paper}")
                if st.button("删除论文", disabled=not confirm):
                    with inference_lock():
                        library.delete(paper)
                        prune_children(library)
                    st.rerun()
        with st.expander("DeepSeek 设置"):
            st.text_input("API Key", type="password", key="key")
        return thread


def show(result, sequence, names):
    with st.chat_message("user"):
        st.write(result["question"])
    with st.chat_message("assistant"):
        if result.get("status") == "unverified":
            st.warning(result.get("error") or "答案尚未通过校验。")
        elif result["answer"]:
            st.markdown(result["answer"])
        else:
            st.warning(result.get("error") or "未生成回答")
        if result["rewritten_question"] != result["question"]:
            st.caption(f'检索改写 · {result["rewritten_question"]}')
        seconds = result.get("generation_seconds")
        first = result.get("first_token_seconds")
        usage = (result.get("usage") or {}).get("total_tokens")
        readings = [f'检索 {result["retrieval_seconds"]*1000:.0f} ms']
        if seconds is not None:
            readings.append(f"生成 {seconds:.2f} s")
        if first is not None:
            readings.append(f"首段 {first:.2f} s")
        if usage is not None:
            readings.append(f"{usage:,} Token")
        st.caption(" · ".join(readings))
        if result.get("trace"):
            with st.expander("检索追踪"):
                for index, step in enumerate(result["trace"], 1):
                    name = step["step"]
                    st.markdown(f"**{index}. {name}**")
                    if name in ("retrieve", "supplement"):
                        st.write(step["query"])
                        for label, field in (("两路融合候选", "candidates"), ("重排序候选", "reranked")):
                            st.caption(label)
                            st.dataframe(step.get(field, []), width="stretch", hide_index=True)
                    else:
                        st.json(step, expanded=False)

        for item in result["sources"]:
            if item["citation_id"] not in result["citations"]:
                continue
            did, start, end = item["document_id"], item["page_start"], item["page_end"]
            page = str(start) if start == end else f"{start}–{end}"
            with st.expander(f'[{item["citation_id"]}] {item["title"]} · 第 {page} 页'):
                st.text(item["text"])
                st.button("跳转到 PDF", key=f'cite_{sequence}_{item["citation_id"]}',
                          disabled=did not in names, on_click=open_pdf, args=(did, start))


def reader(library, names):
    st.subheader("原文阅读")
    if not names:
        st.caption("导入后可读取原始 PDF。")
        return
    if st.session_state.get("pdf_id") not in names:
        open_pdf(next(iter(names)))
    did = st.selectbox("原文论文", list(names), key="pdf_id", format_func=lambda key: names[key]["title"],
                       on_change=lambda: st.session_state.update(pdf_page=1))
    name, raw = library.original_pdf(did)
    number = min(st.session_state.get("pdf_page", 1), names[did]["pages"])
    prev, nxt = st.columns(2)
    prev.button("上一页", disabled=number == 1, on_click=open_pdf, args=(did, number-1))
    nxt.button("下一页", disabled=number == names[did]["pages"], on_click=open_pdf, args=(did, number+1))
    st.caption(f"第 {number} / {names[did]['pages']} 页")
    with pymupdf.open(stream=raw, filetype="pdf") as pdf:
        st.image(pdf[number-1].get_pixmap().tobytes("png"), width="stretch")
    if st.toggle("查看完整 PDF"):
        pdf_viewer(raw, height=600, alt="完整 PDF 阅读器")
    if st.toggle("查看页面结构"):
        try:
            structure = inspect_page(raw, number)
            for table in structure["tables"] + ([structure["numeric_rows"]] if structure["numeric_rows"] else []):
                st.dataframe(table)
            st.text(structure["ordered_text"])
            if structure["formula_lines"]:
                st.caption("公式符号行")
                st.text("\n".join(structure["formula_lines"]))
        except (RuntimeError, ValueError):
            st.warning("此页的结构化提取不可用。")
    st.download_button("下载 PDF", raw, name, mime="application/pdf", on_click="ignore")


def main():
    st.session_state.setdefault("upload_version", 0)
    library = open_library()
    store = ChatStore(library.path)
    names = {paper["document_id"]: paper for paper in library.list_papers()}
    thread = sidebar(library, store, names)
    history = store.history(thread)
    st.title("论文问答工作台")
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        scope_col, mode_col = st.columns(2)
        scope = scope_col.selectbox("检索范围", ["all", *names],
                                    format_func=lambda value: names[value]["title"] if value != "all" else "全库")
        mode = mode_col.selectbox("检索模式", ["V2 · Hybrid + Reranker", "V3 · Adaptive RAG（实验）", "快速 Hybrid"])
        with st.expander("检索设置"):
            parent = st.checkbox("小片段检索，返回父级上下文", value=mode != "快速 Hybrid")
            rewrite = st.checkbox("解析连续提问中的指代", value=True)
            diversify = st.checkbox("比较时覆盖明确指定的论文", value=True)
            structured = st.checkbox("补充表格行和断词修复", value=True)
        with st.container(height=560, border=True):
            for i, item in enumerate(history):
                show(item, i, names)
            if not history:
                st.caption("可选择单篇或在全库比较多篇论文。")
        question = st.chat_input("针对论文提问…", disabled=not names, max_chars=2000)
        if question:
            try:
                client = client_for()
                if client is None:
                    st.warning("请先配置 DeepSeek API Key。")
                else:
                    status, preview = st.empty(), st.empty()
                    buffer = []

                    def stream(delta):
                        buffer.append(delta)
                        preview.markdown("".join(buffer))

                    # Failed attempts do not replace the last usable referential context.
                    prior = next((item for item in reversed(history)
                                  if item["status"] in ("answered", "partial", "abstained") and
                                  item["scope"] == scope), None)
                    previous = prior["rewritten_question"] if prior else None
                    with inference_lock():
                        status.info("准备模型")
                        reranker = reranker_for(device()) if mode == "V2 · Hybrid + Reranker" else None
                        if mode == "V3 · Adaptive RAG（实验）":
                            status.info("制定检索计划")
                            answer = adaptive_ask(
                                question, library, encoder_for(device()), reranker_for(device()),
                                None if scope == "all" else scope, Provider(client),
                                previous=previous, parent=parent, on_status=status.info,
                            )
                        else:
                            answer = ask(question, library, encoder_for(device()), reranker,
                                         None if scope == "all" else scope, client,
                                         previous=previous, parent=parent, rewrite=rewrite,
                                         diversify=diversify, structured=structured,
                                         on_delta=stream, on_status=status.info)
                    preview.empty()
                    store.append(thread, answer)
                    st.rerun()
            except (ValueError, RuntimeError, OSError, sqlite3.Error):
                st.error("问答运行失败，请检查索引、模型或 API 配置。")
    with right:
        reader(library, names)


main()

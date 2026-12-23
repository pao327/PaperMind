"""PaperMind's local research workbench."""

from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

import pymupdf
import streamlit as st
from streamlit_pdf import pdf_viewer
import torch

from papermind.embedding import DenseEncoder, MODEL_REVISION
from papermind.library import Library
from papermind.rag import DeepSeek
from papermind.reranker import CrossEncoder, REVISION
from papermind.stage51 import DEFAULT_DB, ROOT, ask


os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "data/cache/tiktoken"))
st.set_page_config(page_title="PaperMind · 论文工作台", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background: #f7f8f5;}
[data-testid="stSidebar"] {background: #edf2ee; border-right: 1px solid #dbe4de;}
[data-testid="stHeader"] {background: #f7f8f5e8;}
[data-testid="stAppDeployButton"] {display: none;}
[data-testid="stMainBlockContainer"] {max-width: 1500px; padding-top: 2.5rem; padding-bottom: 1rem;}
[data-testid="stChatMessage"] {background: #fff; border: 1px solid #e1e8e2; border-radius: 15px; margin-bottom: .65rem;}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 {color: #153e32;}
.pm-brand {font-size: 1.65rem; font-weight: 780; letter-spacing: -.04em; color: #153e32; margin-bottom: .1rem;}
.pm-header {color: #153e32; font-size: clamp(1.9rem,3.3vw,3rem); font-weight: 780; letter-spacing: -.055em; line-height: 1.16; margin: .2rem 0 .45rem;}
.pm-panel {color: #254b3f; font-size: 1.05rem; font-weight: 700; margin: .15rem 0 .85rem;}
.pm-sub {color: #4c665d; font-size: .92rem; margin-bottom: 1.25rem;}
[data-testid="stExpander"] {background: #fff; border-radius: 12px;}
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button {border-radius: 10px;}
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


def device_name():
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def api_client():
    key = st.session_state.get("api_key", "").strip() or os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return None
    return DeepSeek(key, os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com",
                    os.environ.get("DEEPSEEK_MODEL") or "deepseek-v4-flash")


def open_page(document_id, page=1):
    st.session_state.pdf_paper = document_id
    st.session_state.pdf_page = page


def process_upload(library, upload):
    bar = st.progress(5, text="检查 PDF 与重复记录")
    name = Path(upload.name.replace("\\", "/")).name
    data = upload.getvalue()
    document_id = sha256(data).hexdigest()
    try:
        if library.contains(document_id):
            st.session_state.upload_warning = "重复导入：知识库已有相同的 PDF。"
            st.session_state.upload_version += 1
            st.rerun()
        with TemporaryDirectory() as directory:
            file = Path(directory) / name
            file.write_bytes(data)
            bar.progress(10, text="准备向量模型")
            with inference_lock():
                result = library.import_pdf(file, encoder_for(device_name()),
                                            source=f"local-pdf:{name}",
                                            progress=lambda value, label: bar.progress(value, text=label))
    except (OSError, RuntimeError, ValueError) as error:
        bar.empty()
        message = "PDF 未导入，请确认文件有可提取的文字层且可以打开。"
        if isinstance(error, ValueError) and "no extractable text" in str(error):
            message = "PDF 没有可提取的文字层，扫描件需先 OCR。"
        st.error(message)
        return
    if result["status"] == "duplicate":
        st.session_state.upload_warning = "重复导入：知识库已有相同的 PDF。"
        st.session_state.upload_version += 1
        st.rerun()
    bar.progress(100, text="入库完成")
    open_page(result["document_id"])
    st.session_state.notice = f'已导入 {result["title"]} · {result["pages"]} 页 · {result["chunks"]} 个片段'
    st.session_state.upload_version += 1
    st.rerun()


def delete_selected(library, document_id):
    try:
        library.delete(document_id)
    except (ValueError, RuntimeError):
        st.sidebar.error("论文删除失败，请刷新列表后重试。")
        return
    if st.session_state.get("pdf_paper") == document_id:
        open_page(None)
    if st.session_state.get("scope") == document_id:
        st.session_state.scope = "all"
    st.session_state.notice = "论文已从知识库删除。"
    st.rerun()


def library_sidebar(library, papers):
    with st.sidebar:
        st.markdown('<div class="pm-brand">PaperMind</div>', unsafe_allow_html=True)
        st.caption("个人论文知识库")
        st.divider()
        st.subheader("论文库")
        st.caption(f'{len(papers)} 篇论文 · {sum(p["chunks"] for p in papers)} 个片段')
        upload = st.file_uploader("上传 PDF", type=["pdf"],
                                  key=f'upload_{st.session_state.upload_version}')
        if st.button("导入论文", type="primary", width="stretch", disabled=upload is None):
            process_upload(library, upload)
        if warning := st.session_state.pop("upload_warning", None):
            st.warning(warning)
        if notice := st.session_state.pop("notice", None):
            st.success(notice)

        for paper in papers:
            doc_id = paper["document_id"]
            st.button(paper["title"], key=f"paper_{doc_id}", width="stretch",
                      on_click=open_page, args=(doc_id,))
            st.caption(f'{paper["pages"]} 页 · {paper["chunks"]} 个片段')
        if papers:
            with st.popover("管理论文", width="stretch"):
                ids = {paper["document_id"]: paper["title"] for paper in papers}
                target = st.selectbox("选择要删除的论文", list(ids), format_func=ids.__getitem__)
                confirmed = st.checkbox("确认从知识库删除此论文", key=f"confirm_{target}")
                if st.button("删除论文", disabled=not confirmed, key=f"delete_{target}"):
                    delete_selected(library, target)
        st.divider()
        with st.expander("DeepSeek 设置"):
            st.text_input("API Key", type="password", key="api_key",
                          help="仅在当前浏览器会话内使用。也支持服务进程的 DEEPSEEK_API_KEY。")
            configured = st.session_state.get("api_key") or os.environ.get("DEEPSEEK_API_KEY")
            st.caption("已配置 API Key" if configured else "填写 API Key 后开始问答。")


def show_exchange(exchange, existing, exchange_id):
    with st.chat_message("user"):
        st.write(exchange["question"])
    with st.chat_message("assistant"):
        if exchange["answer"]:
            st.markdown(exchange["answer"])
        elif exchange.get("error"):
            st.warning(exchange["error"])
        else:
            st.info("请先在 DeepSeek 设置中填写 API Key。")
        if exchange.get("retrieval_seconds") is not None:
            seconds = exchange.get("generation_seconds")
            usage = exchange.get("usage") or {}
            tokens = usage.get("total_tokens")
            retrieval = exchange["retrieval_seconds"] * 1000
            text = f"检索 {retrieval:,.0f} ms"
            if seconds is not None:
                text += f"  ·  生成 {seconds:.2f} s"
            if tokens is not None:
                text += f'  ·  {tokens:,} Token（输入 {usage.get("prompt_tokens", "—")} / 输出 {usage.get("completion_tokens", "—")}）'
            st.caption(text)
        citations = set(exchange.get("citations", []))
        for source in exchange.get("sources", []):
            if source["citation_id"] not in citations:
                continue
            start, end = source["page_start"], source["page_end"]
            pages = str(start) if start == end else f"{start}–{end}"
            label = f'[{source["citation_id"]}] {source["title"]} · 第 {pages} 页'
            with st.expander(label):
                st.text(source["text"])
                document_id = source["document_id"]
                st.button("在右侧查看 PDF", key=f'cite_{exchange_id}_{source["citation_id"]}',
                          disabled=document_id not in existing, on_click=open_page,
                          args=(document_id, start))


def preview(library, papers):
    st.markdown('<div class="pm-panel">原文阅读</div>', unsafe_allow_html=True)
    if not papers:
        st.caption("导入后可在这里阅读 PDF。")
        return
    by_id = {paper["document_id"]: paper for paper in papers}
    if st.session_state.get("pdf_paper") not in by_id:
        open_page(next(iter(by_id)))
    paper_id = st.selectbox("论文", list(by_id), format_func=lambda value: by_id[value]["title"],
                            key="pdf_paper", on_change=lambda: st.session_state.update(pdf_page=1))
    paper = by_id[paper_id]
    try:
        name, data = library.original_pdf(paper_id)
    except ValueError:
        st.warning("论文已从知识库删除。")
        return

    before, after = st.columns(2)
    page = min(st.session_state.get("pdf_page", 1), paper["pages"])
    before.button("上一页", width="stretch", disabled=page == 1, on_click=open_page,
                  args=(paper_id, page - 1))
    after.button("下一页", width="stretch", disabled=page == paper["pages"], on_click=open_page,
                 args=(paper_id, page + 1))
    st.caption(f"第 {page} / {paper['pages']} 页")
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        image = pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.1, 1.1), alpha=False)
        st.image(image.tobytes("png"), width="stretch")
    if st.toggle("查看完整 PDF"):
        pdf_viewer(data, height=600, key=f"full_pdf_{paper_id}", alt="完整 PDF 阅读器")
    st.download_button("下载原始 PDF", data, file_name=name, mime="application/pdf",
                       width="stretch", on_click="ignore")


def main():
    st.session_state.setdefault("upload_version", 0)
    st.session_state.setdefault("exchange", [])
    library = Library(Path(os.environ.get("PAPERMIND_WEB_DB", str(DEFAULT_DB))))
    papers = library.list_papers()
    by_id = {paper["document_id"]: paper for paper in papers}
    library_sidebar(library, papers)

    st.markdown('<div class="pm-header">论文问答工作台</div>', unsafe_allow_html=True)
    st.markdown('<div class="pm-sub">在论文间提问，按引用回到原文。</div>', unsafe_allow_html=True)
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        if st.session_state.get("scope") not in {"all", *by_id}:
            st.session_state.scope = "all"
        controls = st.columns([1, 1.2])
        scope = controls[0].selectbox("检索范围", ["all", *by_id], key="scope",
                                      format_func=lambda value: by_id[value]["title"] if value != "all" else "全库")
        mode = controls[1].selectbox("检索模式", ["Hybrid + Reranker", "快速 Hybrid"])
        chat = st.container(height=520, border=True)
        with chat:
            for i, exchange in enumerate(st.session_state.exchange):
                show_exchange(exchange, by_id, i)
            if not st.session_state.exchange:
                st.markdown("#### 开始阅读")
                st.caption("导入论文并选择检索范围，然后输入你的问题。")
        question = st.chat_input("针对论文提问…", disabled=not papers, max_chars=2000)
        if question and question.strip():
            try:
                client = api_client()
                if client is None:
                    st.warning("请先在左侧 DeepSeek 设置中填写 API Key。")
                else:
                    device = device_name()
                    with chat, st.spinner("检索论文并生成带引用的回答…"), inference_lock():
                        reranker = reranker_for(device) if mode == "Hybrid + Reranker" else None
                        result = ask(question.strip(), library, encoder_for(device), reranker, None if scope == "all" else scope, client)
                    st.session_state.exchange.append(result)
                    st.rerun()
            except (OSError, RuntimeError, ValueError):
                st.error("问答未完成，请检查模型文件、论文范围或 API 配置后重试。")
    with right:
        preview(library, papers)


main()

import streamlit as st
import openai
import cohere
import PyPDF2
import faiss
import numpy as np
import tiktoken
import io
import os
import re
from rank_bm25 import BM25Okapi
from tavily import TavilyClient

st.set_page_config(page_title="PDF RAG 챗봇", page_icon="📄", layout="wide")


# ── 텍스트 전처리 ─────────────────────────────────────────────────────────────

def tokenize_for_bm25(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


# ── PDF 처리 ──────────────────────────────────────────────────────────────────

def extract_text_from_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"text": text, "source": filename, "page": i + 1})
    return pages


def chunk_text(pages: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    enc = tiktoken.get_encoding("cl100k_base")
    chunks = []
    for page in pages:
        tokens = enc.encode(page["text"])
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunks.append({
                "text": enc.decode(tokens[start:end]),
                "source": page["source"],
                "page": page["page"],
                "chunk_index": len(chunks),
            })
            if end == len(tokens):
                break
            start += chunk_size - overlap
    return chunks


# ── 임베딩 / 인덱스 ───────────────────────────────────────────────────────────

def get_embeddings(texts: list[str], client: openai.OpenAI) -> np.ndarray:
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return np.array([d.embedding for d in response.data], dtype="float32")


def build_index(chunks: list[dict], client: openai.OpenAI):
    texts = [c["text"] for c in chunks]

    with st.spinner("임베딩 생성 중 (Dense)..."):
        embeddings = get_embeddings(texts, client)

    with st.spinner("BM25 인덱스 생성 중 (Sparse)..."):
        tokenized = [tokenize_for_bm25(t) for t in texts]
        bm25 = BM25Okapi(tokenized)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    st.session_state.faiss_index = index
    st.session_state.bm25 = bm25
    st.session_state.bm25_tokenized = tokenized
    st.session_state.chunks = chunks
    st.session_state.embeddings = embeddings


# ── 하이브리드 검색 ───────────────────────────────────────────────────────────

def dense_search(query: str, client: openai.OpenAI, top_k: int) -> list[tuple[int, float]]:
    q_emb = get_embeddings([query], client)
    distances, indices = st.session_state.faiss_index.search(q_emb, top_k)
    return [(int(idx), float(dist)) for idx, dist in zip(indices[0], distances[0]) if idx >= 0]


def sparse_search(query: str, top_k: int) -> list[tuple[int, float]]:
    tokens = tokenize_for_bm25(query)
    scores = st.session_state.bm25.get_scores(tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in top_indices]


def reciprocal_rank_fusion(
    dense_results: list[tuple[int, float]],
    sparse_results: list[tuple[int, float]],
    k: int = 60,
    dense_weight: float = 0.5,
    sparse_weight: float = 0.5,
) -> list[tuple[int, float]]:
    rrf_scores: dict[int, float] = {}
    for rank, (idx, _) in enumerate(dense_results):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + dense_weight / (k + rank + 1)
    for rank, (idx, _) in enumerate(sparse_results):
        rrf_scores[idx] = rrf_scores.get(idx, 0.0) + sparse_weight / (k + rank + 1)
    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


def rerank_with_cohere(
    query: str,
    candidates: list[dict],
    co_client: cohere.Client,
    top_n: int,
) -> list[dict]:
    documents = [c["text"] for c in candidates]
    response = co_client.rerank(
        model="rerank-v3.5",
        query=query,
        documents=documents,
        top_n=top_n,
    )
    reranked = []
    for r in response.results:
        chunk = candidates[r.index].copy()
        chunk["rerank_score"] = r.relevance_score
        reranked.append(chunk)
    return reranked


def hybrid_retrieve(
    query: str,
    openai_client: openai.OpenAI,
    top_k: int,
    dense_weight: float,
    sparse_weight: float,
    use_reranker: bool,
    cohere_api_key: str,
    rerank_top_n: int,
) -> tuple[list[dict], list[dict]]:
    fetch_k = max(top_k * 3, 20)
    dense_res = dense_search(query, openai_client, fetch_k)
    sparse_res = sparse_search(query, fetch_k)
    fused = reciprocal_rank_fusion(dense_res, sparse_res,
                                    dense_weight=dense_weight,
                                    sparse_weight=sparse_weight)
    candidate_chunks = []
    for chunk_idx, rrf_score in fused[:fetch_k]:
        chunk = st.session_state.chunks[chunk_idx].copy()
        chunk["rrf_score"] = rrf_score
        chunk["dense_score"] = next((d for i, d in dense_res if i == chunk_idx), None)
        chunk["sparse_score"] = next((s for i, s in sparse_res if i == chunk_idx), None)
        candidate_chunks.append(chunk)

    if use_reranker and cohere_api_key:
        co = cohere.Client(api_key=cohere_api_key)
        final = rerank_with_cohere(query, candidate_chunks, co, rerank_top_n)
    else:
        final = candidate_chunks[:top_k]

    return final, candidate_chunks


# ── Tavily 웹 검색 ────────────────────────────────────────────────────────────

def web_search(query: str, tavily_api_key: str, max_results: int) -> list[dict]:
    """Tavily로 웹 검색 후 결과를 통일된 청크 형식으로 반환합니다."""
    client = TavilyClient(api_key=tavily_api_key)
    response = client.search(
        query=query,
        max_results=max_results,
        include_answer=False,
        include_raw_content=False,
    )
    results = []
    for r in response.get("results", []):
        results.append({
            "text": r.get("content", ""),
            "source": r.get("url", ""),
            "title": r.get("title", ""),
            "score": r.get("score", 0.0),
            "type": "web",
        })
    return results


# ── 프롬프트 구성 ─────────────────────────────────────────────────────────────

def build_prompt(
    query: str,
    doc_chunks: list[dict],
    web_results: list[dict],
) -> str:
    parts = []

    if doc_chunks:
        doc_context = "\n\n---\n\n".join(
            f"[문서: {c['source']} / 페이지 {c['page']}]\n{c['text']}"
            for c in doc_chunks
        )
        parts.append(f"[업로드된 문서 내용]\n{doc_context}")

    if web_results:
        web_context = "\n\n---\n\n".join(
            f"[웹: {r.get('title', r['source'])} ({r['source']})]\n{r['text']}"
            for r in web_results
        )
        parts.append(f"[웹 검색 결과]\n{web_context}")

    if not parts:
        return query

    context_block = "\n\n" + "=" * 40 + "\n\n".join(parts)
    return (
        "아래의 참고 자료를 바탕으로 질문에 답하세요. "
        "자료에 없는 내용은 모른다고 답하세요.\n"
        + context_block
        + f"\n\n[질문]\n{query}"
    )


# ── 세션 상태 초기화 ─────────────────────────────────────────────────────────

for key in ("messages", "faiss_index", "bm25", "bm25_tokenized",
            "chunks", "embeddings", "processed_files"):
    if key not in st.session_state:
        st.session_state[key] = [] if key in ("messages", "processed_files") else None


# ── 사이드바 ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ 설정")

    # API Keys
    st.subheader("🔑 API Keys")
    api_key = st.text_input("OpenAI API Key", type="password",
                             value=os.environ.get("OPENAI_API_KEY", ""))
    cohere_api_key = st.text_input("Cohere API Key (리랭커용, 선택)",
                                    type="password",
                                    value=os.environ.get("COHERE_API_KEY", ""))
    tavily_api_key = st.text_input("Tavily API Key (웹 검색용, 선택)",
                                    type="password",
                                    value=os.environ.get("TAVILY_API_KEY", ""))

    st.divider()

    # PDF 업로드
    st.subheader("📄 PDF 업로드")
    uploaded_files = st.file_uploader("PDF 파일을 업로드하세요",
                                       type="pdf", accept_multiple_files=True)

    st.divider()

    # 청크 설정
    st.subheader("🔧 청크 설정")
    chunk_size = st.slider("청크 크기 (토큰)", 100, 2000, 500, 50)
    overlap = st.slider("오버랩 크기 (토큰)", 0, 500, 50, 10)

    st.divider()

    # 하이브리드 검색
    st.subheader("🔍 하이브리드 검색 설정")
    dense_weight = st.slider("Dense 가중치", 0.0, 1.0, 0.5, 0.05)
    sparse_weight = st.slider("Sparse 가중치", 0.0, 1.0, 0.5, 0.05)
    top_k = st.slider("검색 청크 수 (Top-K)", 1, 10, 5, 1)

    st.divider()

    # 리랭커
    st.subheader("🏆 리랭커 설정")
    use_reranker = st.toggle("Cohere 리랭커 사용", value=bool(cohere_api_key))
    rerank_top_n = st.slider("리랭킹 후 최종 청크 수", 1, top_k, min(3, top_k), 1,
                              disabled=not use_reranker)
    if use_reranker and not cohere_api_key:
        st.warning("리랭커를 사용하려면 Cohere API Key를 입력하세요.")

    st.divider()

    # 웹 검색
    st.subheader("🌐 웹 검색 설정")
    use_web_search = st.toggle("Tavily 웹 검색 사용", value=bool(tavily_api_key))
    web_max_results = st.slider("웹 검색 결과 수", 1, 10, 3, 1,
                                 disabled=not use_web_search)
    if use_web_search and not tavily_api_key:
        st.warning("웹 검색을 사용하려면 Tavily API Key를 입력하세요.")

    st.divider()

    # 문서 처리
    if st.button("📥 문서 처리 / 인덱스 재구성", use_container_width=True):
        if not api_key:
            st.error("OpenAI API Key를 입력하세요.")
        elif not uploaded_files:
            st.error("PDF 파일을 먼저 업로드하세요.")
        else:
            client = openai.OpenAI(api_key=api_key)
            all_chunks, file_names = [], []
            with st.spinner("PDF 텍스트 추출 중..."):
                for f in uploaded_files:
                    pages = extract_text_from_pdf(f.read(), f.name)
                    all_chunks.extend(chunk_text(pages, chunk_size, overlap))
                    file_names.append(f.name)
            build_index(all_chunks, client)
            st.session_state.processed_files = file_names
            st.success(f"✅ {len(all_chunks)}개 청크 처리 완료!")
            st.rerun()

    if st.session_state.chunks:
        st.success(f"✅ {len(st.session_state.chunks)}개 청크 인덱싱 완료")
        if st.session_state.processed_files:
            st.caption("처리된 파일: " + ", ".join(st.session_state.processed_files))

    if st.button("🗑️ 대화 초기화", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── 검색 결과 렌더링 ──────────────────────────────────────────────────────────

def render_doc_chunks(chunks: list[dict], used_reranker: bool, candidates: list[dict]):
    label = "📄 문서 검색 결과 (하이브리드" + (" + 리랭커" if used_reranker else "") + ")"
    with st.expander(label):
        if used_reranker and candidates:
            st.caption(f"리랭킹 전 후보 {len(candidates)}개 → 최종 {len(chunks)}개 선택")
        for i, chunk in enumerate(chunks, 1):
            score_parts = []
            if "rerank_score" in chunk:
                score_parts.append(f"Rerank: {chunk['rerank_score']:.4f}")
            if "rrf_score" in chunk:
                score_parts.append(f"RRF: {chunk['rrf_score']:.5f}")
            if chunk.get("dense_score") is not None:
                score_parts.append(f"Dense L2: {chunk['dense_score']:.4f}")
            if chunk.get("sparse_score") is not None:
                score_parts.append(f"BM25: {chunk['sparse_score']:.4f}")
            st.markdown(
                f"**[{i}] {chunk['source']} — 페이지 {chunk['page']}**  \n"
                f"_{' | '.join(score_parts)}_"
            )
            st.text(chunk["text"][:400] + ("..." if len(chunk["text"]) > 400 else ""))
            if i < len(chunks):
                st.divider()


def render_web_results(results: list[dict]):
    with st.expander(f"🌐 웹 검색 결과 ({len(results)}건)"):
        for i, r in enumerate(results, 1):
            st.markdown(
                f"**[{i}] [{r.get('title', r['source'])}]({r['source']})**  \n"
                f"_Tavily Score: {r.get('score', 0.0):.4f}_"
            )
            st.text(r["text"][:400] + ("..." if len(r["text"]) > 400 else ""))
            if i < len(results):
                st.divider()


# ── 메인 UI ───────────────────────────────────────────────────────────────────

st.title("📄 PDF RAG 챗봇")

# 활성 기능 뱃지
badges = ["하이브리드 검색(Dense+BM25)"]
if use_reranker and cohere_api_key:
    badges.append("Cohere 리랭커")
if use_web_search and tavily_api_key:
    badges.append("Tavily 웹 검색")
st.caption(" · ".join(badges) + " · GPT-4o-mini")

# 대화 이력
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("doc_chunks"):
            render_doc_chunks(msg["doc_chunks"],
                              msg.get("used_reranker", False),
                              msg.get("candidates", []))
        if msg.get("web_results"):
            render_web_results(msg["web_results"])

# 입력
if prompt := st.chat_input("질문을 입력하세요..."):
    has_pdf = bool(st.session_state.faiss_index)
    has_web = use_web_search and bool(tavily_api_key)

    if not api_key:
        st.error("사이드바에 OpenAI API Key를 입력하세요.")
        st.stop()
    if not has_pdf and not has_web:
        st.error("PDF를 업로드하여 인덱싱하거나, Tavily 웹 검색을 활성화하세요.")
        st.stop()

    openai_client = openai.OpenAI(api_key=api_key)

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        doc_chunks, candidates, web_results = [], [], []

        # 문서 검색
        if has_pdf:
            with st.spinner("문서 검색 중..."):
                doc_chunks, candidates = hybrid_retrieve(
                    query=prompt,
                    openai_client=openai_client,
                    top_k=top_k,
                    dense_weight=dense_weight,
                    sparse_weight=sparse_weight,
                    use_reranker=use_reranker,
                    cohere_api_key=cohere_api_key,
                    rerank_top_n=rerank_top_n,
                )

        # 웹 검색
        if has_web:
            with st.spinner("웹 검색 중..."):
                try:
                    web_results = web_search(prompt, tavily_api_key, web_max_results)
                except Exception as e:
                    st.warning(f"웹 검색 오류: {e}")

        # 응답 생성
        full_prompt = build_prompt(prompt, doc_chunks, web_results)
        stream = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system",
                 "content": "당신은 주어진 문서와 웹 검색 결과를 기반으로 정확하게 답변하는 AI 어시스턴트입니다."},
                {"role": "user", "content": full_prompt},
            ],
            stream=True,
        )
        response_text = st.write_stream(stream)

        # 검색 결과 표시
        used_reranker = use_reranker and bool(cohere_api_key)
        if doc_chunks:
            render_doc_chunks(doc_chunks, used_reranker, candidates)
        if web_results:
            render_web_results(web_results)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response_text,
        "doc_chunks": doc_chunks,
        "candidates": candidates,
        "web_results": web_results,
        "used_reranker": used_reranker,
    })

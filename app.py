"""
VidyaRAG — Multi-document RAG Engine
Streamlit frontend with dark theme, hybrid retrieval, and citation tracking.
"""

import os
import sys
import time
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.ingestion import DocumentIngester
from src.retriever import HybridRetriever
from src.rag_chain import RAGChain

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="VidyaRAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background: #0D1117; color: #E6EDF3; }

section[data-testid="stSidebar"] {
  background: #161B22;
  border-right: 1px solid #21262D;
}

/* Chat bubbles */
.user-bubble {
  background: #1F6FEB22;
  border: 1px solid #1F6FEB55;
  border-radius: 12px 12px 4px 12px;
  padding: 0.9rem 1.1rem;
  margin: 0.5rem 0 0.5rem 15%;
  color: #E6EDF3;
  font-size: 0.92rem;
  line-height: 1.6;
}
.assistant-bubble {
  background: #161B22;
  border: 1px solid #30363D;
  border-radius: 12px 12px 12px 4px;
  padding: 1rem 1.2rem;
  margin: 0.5rem 15% 0.5rem 0;
  color: #E6EDF3;
  font-size: 0.92rem;
  line-height: 1.7;
}
.assistant-bubble code {
  background: #0D1117;
  padding: 2px 6px;
  border-radius: 4px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.85em;
  color: #79C0FF;
}

/* Citation chips */
.citation-chip {
  display: inline-block;
  background: #21262D;
  border: 1px solid #30363D;
  border-radius: 6px;
  padding: 3px 10px;
  font-size: 0.72rem;
  color: #58A6FF;
  margin: 2px 3px 0 0;
  font-family: 'JetBrains Mono', monospace;
  cursor: default;
}
.citation-chip:hover { border-color: #58A6FF; }

/* Retrieval badge */
.badge-hybrid  { background: rgba(88,166,255,0.12); color: #58A6FF; padding: 2px 8px; border-radius: 20px; font-size: 0.7rem; font-weight: 600; }
.badge-vector  { background: rgba(0,200,150,0.12);  color: #00C896; padding: 2px 8px; border-radius: 20px; font-size: 0.7rem; font-weight: 600; }
.badge-bm25    { background: rgba(255,165,0,0.12);  color: #FFA500; padding: 2px 8px; border-radius: 20px; font-size: 0.7rem; font-weight: 600; }

/* Metric box */
.metric-box {
  background: #161B22;
  border: 1px solid #30363D;
  border-radius: 8px;
  padding: 0.75rem 1rem;
  text-align: center;
}
.metric-label { font-size: 0.7rem; color: #8B949E; text-transform: uppercase; letter-spacing: 0.06em; }
.metric-value { font-size: 1.3rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; color: #58A6FF; margin-top: 3px; }

/* Hero */
.hero {
  background: linear-gradient(135deg, #161B22, #0D1117 60%, #1C2128);
  border: 1px solid #21262D;
  border-radius: 12px;
  padding: 1.5rem 2rem;
  margin-bottom: 1.2rem;
}
.hero-title {
  font-size: 1.75rem;
  font-weight: 700;
  font-family: 'JetBrains Mono', monospace;
  background: linear-gradient(90deg, #58A6FF, #BC8CFF);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero-sub { color: #8B949E; font-size: 0.85rem; margin-top: 0.3rem; }

/* Arch pill */
.arch-pill {
  display: inline-block;
  background: #1C2128;
  border: 1px solid #30363D;
  border-radius: 20px;
  padding: 3px 12px;
  font-size: 0.73rem;
  color: #8B949E;
  margin: 3px 3px 0 0;
}

/* Source card */
.source-card {
  background: #161B22;
  border: 1px solid #30363D;
  border-radius: 8px;
  padding: 0.7rem 0.9rem;
  margin-bottom: 0.5rem;
  font-size: 0.8rem;
}

/* Faithfulness bar */
.faith-bar-wrap { background: #21262D; border-radius: 4px; height: 6px; margin-top: 4px; }
.faith-bar      { height: 100%; border-radius: 4px; }

/* Upload area */
.stFileUploader > div {
  background: #161B22 !important;
  border: 2px dashed #30363D !important;
  border-radius: 10px !important;
}

/* Input */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
  background: #161B22 !important;
  border-color: #30363D !important;
  color: #E6EDF3 !important;
  border-radius: 8px !important;
}

/* Buttons */
.stButton > button {
  background: linear-gradient(135deg, #1F6FEB, #0D47A1);
  color: white; border: none; border-radius: 8px;
  font-weight: 600; font-size: 0.88rem;
  padding: 0.5rem 1.2rem; width: 100%;
}
.stButton > button:hover { opacity: 0.88; }

hr { border-color: #21262D !important; }

.stTabs [data-baseweb="tab-list"] {
  background: #161B22; border-radius: 8px; gap: 4px;
  padding: 4px; border: 1px solid #21262D;
}
.stTabs [data-baseweb="tab"] {
  background: transparent; color: #8B949E;
  border-radius: 6px; font-size: 0.83rem; font-weight: 500;
}
.stTabs [aria-selected="true"] {
  background: #1F6FEB !important; color: #fff !important;
}

.empty-state {
  text-align: center; padding: 4rem 1rem; color: #8B949E; font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────────────────────

def init_state():
    defaults = {
        "api_key": "",
        "ingester": None,
        "retriever": None,
        "rag_chain": None,
        "messages": [],           # {"role": "user"|"assistant", "content": ..., "meta": ...}
        "docs_loaded": [],        # list of {filename, stats}
        "index_built": False,
        "total_chunks": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ── Helpers ───────────────────────────────────────────────────────────────────

def get_or_create_components(api_key: str):
    """Lazily initialise LangChain components when API key is available."""
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI

    if st.session_state.retriever is None:
        embeddings = OpenAIEmbeddings(api_key=api_key, model="text-embedding-3-small")
        st.session_state.retriever = HybridRetriever(
            embeddings=embeddings,
            vector_top_k=12,
            bm25_top_k=12,
            final_top_k=5,
        )
        st.session_state.ingester = DocumentIngester(chunk_size=800, chunk_overlap=150)

    if st.session_state.rag_chain is None:
        llm = ChatOpenAI(
            api_key=api_key,
            model="gpt-4o-mini",
            temperature=0.1,
            max_tokens=1024,
        )
        st.session_state.rag_chain = RAGChain(llm=llm, max_history_turns=6)

def faithfulness_color(score: float) -> str:
    if score >= 0.75: return "#00C896"
    if score >= 0.50: return "#FFA500"
    return "#FF4D6D"

def retrieval_badge(method: str) -> str:
    cls = f"badge-{method}"
    icons = {"hybrid": "⚡ Hybrid", "vector": "🔷 Vector", "bm25": "🔑 BM25"}
    label = icons.get(method, method)
    return f'<span class="{cls}">{label}</span>'

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:0.5rem 0 1rem;">
      <div style="font-size:2rem;">🧠</div>
      <div style="font-family:'JetBrains Mono',monospace;font-size:1rem;
                  font-weight:700;color:#BC8CFF;">VidyaRAG</div>
      <div style="font-size:0.71rem;color:#8B949E;margin-top:2px;">
        Hybrid RAG · FAISS + BM25 · GPT-4o-mini
      </div>
    </div><hr>
    """, unsafe_allow_html=True)

    # API Key
    st.markdown("**🔑 OpenAI API Key**")
    api_key_input = st.text_input(
        "API Key", type="password",
        placeholder="sk-...",
        label_visibility="collapsed",
        value=st.session_state.api_key,
    )
    if api_key_input:
        st.session_state.api_key = api_key_input
        os.environ["OPENAI_API_KEY"] = api_key_input

    st.markdown("<hr>", unsafe_allow_html=True)

    # Document upload
    st.markdown("**📂 Upload Documents**")
    uploaded_files = st.file_uploader(
        "Upload PDFs or TXT files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files and st.session_state.api_key:
        if st.button("⚙️ Build Index", use_container_width=True):
            try:
                get_or_create_components(st.session_state.api_key)
                progress_bar = st.progress(0)
                status_text = st.empty()

                all_chunks = []
                for i, uf in enumerate(uploaded_files):
                    status_text.text(f"Ingesting {uf.name}…")
                    progress_bar.progress((i) / len(uploaded_files) * 0.5)

                    doc = st.session_state.ingester.ingest_bytes(
                        uf.read(), uf.name
                    )
                    all_chunks.extend(doc.chunks)

                    # Track loaded docs
                    if not any(d["filename"] == uf.name for d in st.session_state.docs_loaded):
                        st.session_state.docs_loaded.append({
                            "filename": uf.name,
                            "stats": doc.summary_stats,
                            "pages": doc.total_pages,
                            "chunks": doc.total_chunks,
                        })

                status_text.text("Building vector + BM25 indices…")
                progress_bar.progress(0.7)

                def prog_cb(msg, val):
                    status_text.text(msg)
                    progress_bar.progress(0.7 + val * 0.3)

                st.session_state.retriever.build_index(all_chunks, progress_callback=prog_cb)
                st.session_state.total_chunks = len(all_chunks)
                st.session_state.index_built = True

                progress_bar.progress(1.0)
                status_text.text("✅ Index ready!")
                time.sleep(0.8)
                status_text.empty()
                progress_bar.empty()
                st.rerun()

            except Exception as e:
                st.error(f"Ingestion error: {e}")

    elif uploaded_files and not st.session_state.api_key:
        st.warning("⚠️ Enter your OpenAI API key first.")

    # Loaded docs list
    if st.session_state.docs_loaded:
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("**📚 Loaded Documents**")
        for doc in st.session_state.docs_loaded:
            st.markdown(f"""
            <div class="source-card">
              <div style="color:#E6EDF3;font-weight:600;font-size:0.78rem;">
                📄 {doc['filename']}
              </div>
              <div style="color:#8B949E;margin-top:3px;">
                {doc['pages']} pages · {doc['chunks']} chunks · {doc['stats'].get('total_words',0):,} words
              </div>
            </div>""", unsafe_allow_html=True)

    # Settings
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("**⚙️ Retrieval Settings**")
    top_k = st.slider("Top-K chunks", 3, 10, 5, help="Number of chunks to retrieve")
    if st.session_state.retriever:
        st.session_state.retriever.final_top_k = top_k

    filter_source = None
    if len(st.session_state.docs_loaded) > 1:
        source_options = ["All documents"] + [d["filename"] for d in st.session_state.docs_loaded]
        selected_source = st.selectbox("Filter by document", source_options)
        if selected_source != "All documents":
            filter_source = selected_source

    # Stats
    if st.session_state.index_built:
        st.markdown("<hr>", unsafe_allow_html=True)
        stats = st.session_state.retriever.get_index_stats()
        st.markdown(f"""
        <div style="font-size:0.75rem;color:#8B949E;line-height:2;">
          <b style="color:#E6EDF3;">Index Stats</b><br>
          Chunks: <b style="color:#58A6FF;">{stats['total_chunks']}</b><br>
          Documents: <b style="color:#58A6FF;">{stats['unique_sources']}</b><br>
          FAISS: <b style="color:#00C896;">✓</b> &nbsp; BM25: <b style="color:#00C896;">✓</b>
        </div>
        """, unsafe_allow_html=True)

    if st.session_state.messages:
        st.markdown("<hr>", unsafe_allow_html=True)
        if st.button("🗑 Clear Chat", use_container_width=True):
            st.session_state.messages = []
            if st.session_state.rag_chain:
                st.session_state.rag_chain.clear_history()
            st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.72rem;color:#8B949E;line-height:1.8;">
      <b style="color:#E6EDF3;">Architecture</b><br>
      • FAISS dense vector search<br>
      • BM25 Okapi sparse retrieval<br>
      • RRF score fusion<br>
      • Cross-encoder re-ranking<br>
      • Context compression<br>
      • Citation tracking<br>
      • Conversation memory
    </div>
    """, unsafe_allow_html=True)

# ── Main Area ─────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero">
  <div class="hero-title">🧠 VidyaRAG</div>
  <div class="hero-sub">Multi-document hybrid RAG engine with citation tracking</div>
  <div style="margin-top:0.8rem;">
    <span class="arch-pill">FAISS Vector Search</span>
    <span class="arch-pill">BM25 Keyword Search</span>
    <span class="arch-pill">RRF Fusion</span>
    <span class="arch-pill">Re-ranking</span>
    <span class="arch-pill">Context Compression</span>
    <span class="arch-pill">LangChain</span>
    <span class="arch-pill">GPT-4o-mini</span>
  </div>
</div>
""", unsafe_allow_html=True)

tab_chat, tab_retrieval, tab_history = st.tabs(
    ["💬 Chat", "🔬 Retrieval Inspector", "📜 History"]
)

# ── Tab 1: Chat ───────────────────────────────────────────────────────────────

with tab_chat:
    # Empty state
    if not st.session_state.index_built:
        st.markdown("""
        <div class="empty-state">
          <div style="font-size:3rem;margin-bottom:1rem;">📄</div>
          <div style="font-size:1.05rem;color:#E6EDF3;font-weight:600;margin-bottom:0.5rem;">
            No documents loaded yet
          </div>
          <div>Upload PDFs or TXT files in the sidebar and click <b>Build Index</b><br>
          to start chatting with your documents.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Metrics row
        m1, m2, m3, m4 = st.columns(4)
        stats = st.session_state.retriever.get_index_stats()
        with m1:
            st.markdown(f"""<div class="metric-box">
              <div class="metric-label">Documents</div>
              <div class="metric-value">{stats['unique_sources']}</div>
            </div>""", unsafe_allow_html=True)
        with m2:
            st.markdown(f"""<div class="metric-box">
              <div class="metric-label">Chunks Indexed</div>
              <div class="metric-value">{stats['total_chunks']}</div>
            </div>""", unsafe_allow_html=True)
        with m3:
            turns = len(st.session_state.messages) // 2
            st.markdown(f"""<div class="metric-box">
              <div class="metric-label">Chat Turns</div>
              <div class="metric-value">{turns}</div>
            </div>""", unsafe_allow_html=True)
        with m4:
            model = "gpt-4o-mini"
            st.markdown(f"""<div class="metric-box">
              <div class="metric-label">Model</div>
              <div class="metric-value" style="font-size:0.85rem;margin-top:6px;">{model}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Render chat history
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f'<div class="user-bubble">👤 {msg["content"]}</div>',
                            unsafe_allow_html=True)
            else:
                meta = msg.get("meta", {})
                answer_html = msg["content"].replace("\n", "<br>")
                st.markdown(f'<div class="assistant-bubble">🧠 {answer_html}</div>',
                            unsafe_allow_html=True)

                # Citations
                citations = meta.get("citations", [])
                if citations:
                    chips = " ".join(
                        f'<span class="citation-chip" title="{c["snippet"]}">'
                        f'📎 {c["source"]} · p.{c["page"]}</span>'
                        for c in citations
                    )
                    st.markdown(
                        f'<div style="margin:-0.3rem 0 0.4rem 0;">{chips}</div>',
                        unsafe_allow_html=True,
                    )

                # Stats row
                faith = meta.get("faithfulness", 0)
                latency = meta.get("latency_ms", 0)
                ctx_used = meta.get("context_used", 0)
                fc = faithfulness_color(faith)
                st.markdown(f"""
                <div style="font-size:0.72rem;color:#8B949E;margin-bottom:0.8rem;
                            display:flex;gap:1rem;flex-wrap:wrap;">
                  <span>🎯 Faithfulness:
                    <b style="color:{fc};">{faith*100:.0f}%</b></span>
                  <span>⚡ {latency}ms</span>
                  <span>📦 {ctx_used} chunks used</span>
                </div>
                """, unsafe_allow_html=True)

        # Query input
        with st.form("chat_form", clear_on_submit=True):
            col_input, col_btn = st.columns([5, 1])
            with col_input:
                user_query = st.text_input(
                    "Ask a question",
                    placeholder="What does the document say about…?",
                    label_visibility="collapsed",
                )
            with col_btn:
                submitted = st.form_submit_button("Send ➤")

        if submitted and user_query.strip():
            if not st.session_state.api_key:
                st.error("Please enter your OpenAI API key in the sidebar.")
            else:
                # Add user message
                st.session_state.messages.append({
                    "role": "user", "content": user_query
                })

                with st.spinner("Retrieving & generating…"):
                    try:
                        get_or_create_components(st.session_state.api_key)

                        # Retrieve
                        chunks = st.session_state.retriever.retrieve(
                            user_query,
                            filter_source=filter_source,
                        )

                        # Generate
                        response = st.session_state.rag_chain.query(
                            user_query, chunks
                        )

                        # Store assistant message
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": response.answer,
                            "meta": {
                                "citations": [
                                    {
                                        "source": c.source,
                                        "page": c.page,
                                        "snippet": c.snippet,
                                        "relevance": c.relevance,
                                    }
                                    for c in response.citations
                                ],
                                "faithfulness": response.faithfulness_score,
                                "latency_ms": response.latency_ms,
                                "context_used": response.context_used,
                                "chunks": [
                                    {
                                        "text": rc.document.page_content,
                                        "source": rc.document.metadata.get("source"),
                                        "page": rc.document.metadata.get("page"),
                                        "method": rc.retrieval_method,
                                        "rrf_score": rc.rrf_score,
                                        "rerank_score": rc.rerank_score,
                                        "vector_rank": rc.vector_rank,
                                        "bm25_rank": rc.bm25_rank,
                                        "final_rank": rc.final_rank,
                                    }
                                    for rc in response.retrieved_chunks
                                ],
                            },
                        })
                        st.rerun()

                    except Exception as e:
                        st.error(f"Error: {e}")
                        if "api" in str(e).lower() or "auth" in str(e).lower():
                            st.info("Check your OpenAI API key.")

# ── Tab 2: Retrieval Inspector ────────────────────────────────────────────────

with tab_retrieval:
    st.markdown("#### 🔬 Retrieval Inspector")
    st.markdown(
        "Inspect exactly how each answer was retrieved — which chunks came from "
        "FAISS vs BM25, their RRF scores, and re-ranking results.",
        unsafe_allow_html=False,
    )

    # Find the last assistant message with chunk metadata
    last_chunks = None
    last_query = None
    for msg in reversed(st.session_state.messages):
        if msg["role"] == "assistant" and msg.get("meta", {}).get("chunks"):
            last_chunks = msg["meta"]["chunks"]
            break
    for msg in reversed(st.session_state.messages):
        if msg["role"] == "user":
            last_query = msg["content"]
            break

    if not last_chunks:
        st.markdown("""
        <div class="empty-state">
          <div style="font-size:2rem;margin-bottom:0.8rem;">🔍</div>
          Ask a question in the Chat tab to see retrieval details here.
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"**Last query:** `{last_query}`")
        st.markdown(f"**{len(last_chunks)} chunks retrieved**")
        st.markdown("<br>", unsafe_allow_html=True)

        for i, chunk in enumerate(last_chunks):
            method = chunk.get("method", "hybrid")
            rrf = chunk.get("rrf_score", 0)
            rerank = chunk.get("rerank_score", 0)
            vr = chunk.get("vector_rank")
            br = chunk.get("bm25_rank")
            source = chunk.get("source", "?")
            page = chunk.get("page", "?")
            text = chunk.get("text", "")

            vr_str = f"#{vr}" if vr else "—"
            br_str = f"#{br}" if br else "—"

            with st.expander(
                f"Rank #{i+1} · {source} · p.{page} · {method.upper()}",
                expanded=(i == 0),
            ):
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.markdown(f"""<div class="metric-box">
                      <div class="metric-label">Method</div>
                      <div class="metric-value" style="font-size:0.9rem;margin-top:6px;">
                        {retrieval_badge(method)}
                      </div></div>""", unsafe_allow_html=True)
                with c2:
                    st.markdown(f"""<div class="metric-box">
                      <div class="metric-label">RRF Score</div>
                      <div class="metric-value">{rrf:.4f}</div>
                    </div>""", unsafe_allow_html=True)
                with c3:
                    st.markdown(f"""<div class="metric-box">
                      <div class="metric-label">Re-rank Score</div>
                      <div class="metric-value">{rerank:.3f}</div>
                    </div>""", unsafe_allow_html=True)
                with c4:
                    st.markdown(f"""<div class="metric-box">
                      <div class="metric-label">FAISS / BM25</div>
                      <div class="metric-value" style="font-size:0.9rem;margin-top:6px;">
                        {vr_str} / {br_str}
                      </div></div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**Chunk text:**")
                st.markdown(
                    f'<div style="background:#0D1117;border:1px solid #21262D;'
                    f'border-radius:6px;padding:0.8rem;font-size:0.82rem;'
                    f'color:#C9D1D9;line-height:1.7;">{text[:600]}…</div>',
                    unsafe_allow_html=True,
                )

        # Retrieval method breakdown chart
        import plotly.graph_objects as go

        methods = [c.get("method", "hybrid") for c in last_chunks]
        method_counts = {m: methods.count(m) for m in set(methods)}
        colors = {"hybrid": "#58A6FF", "vector": "#00C896", "bm25": "#FFA500"}

        fig = go.Figure(go.Bar(
            x=list(method_counts.keys()),
            y=list(method_counts.values()),
            marker_color=[colors.get(m, "#8B949E") for m in method_counts.keys()],
            text=list(method_counts.values()),
            textposition="outside",
        ))
        fig.update_layout(
            title="Retrieval Method Breakdown",
            paper_bgcolor="#161B22", plot_bgcolor="#0D1117",
            font=dict(color="#E6EDF3"),
            height=250,
            margin=dict(l=20, r=20, t=40, b=20),
            xaxis=dict(gridcolor="#21262D"),
            yaxis=dict(gridcolor="#21262D"),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ── Tab 3: History ────────────────────────────────────────────────────────────

with tab_history:
    st.markdown("#### 📜 Conversation History & Metrics")

    if not st.session_state.messages:
        st.markdown("""
        <div class="empty-state">
          No conversation yet. Start chatting!
        </div>""", unsafe_allow_html=True)
    else:
        # Build history table
        import pandas as pd

        rows = []
        pairs = []
        msgs = st.session_state.messages
        for i in range(0, len(msgs) - 1, 2):
            if msgs[i]["role"] == "user" and msgs[i+1]["role"] == "assistant":
                meta = msgs[i+1].get("meta", {})
                rows.append({
                    "Turn": len(rows) + 1,
                    "Query": msgs[i]["content"][:60] + "…" if len(msgs[i]["content"]) > 60 else msgs[i]["content"],
                    "Faithfulness": f"{meta.get('faithfulness', 0)*100:.0f}%",
                    "Latency (ms)": meta.get("latency_ms", 0),
                    "Chunks Used": meta.get("context_used", 0),
                    "Citations": len(meta.get("citations", [])),
                })

        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            # Faithfulness trend
            if len(rows) > 1:
                import plotly.graph_objects as go

                faith_vals = [float(r["Faithfulness"].replace("%", "")) for r in rows]
                latency_vals = [r["Latency (ms)"] for r in rows]
                turns = [r["Turn"] for r in rows]

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=turns, y=faith_vals,
                    mode="lines+markers",
                    name="Faithfulness %",
                    line=dict(color="#00C896", width=2),
                    marker=dict(size=8),
                ))
                fig.add_trace(go.Scatter(
                    x=turns, y=[l/10 for l in latency_vals],
                    mode="lines+markers",
                    name="Latency (÷10 ms)",
                    line=dict(color="#58A6FF", width=2, dash="dot"),
                    marker=dict(size=8),
                    yaxis="y2",
                ))
                fig.update_layout(
                    title="Faithfulness & Latency per Turn",
                    paper_bgcolor="#161B22", plot_bgcolor="#0D1117",
                    font=dict(color="#E6EDF3"),
                    height=300,
                    margin=dict(l=20, r=20, t=50, b=20),
                    xaxis=dict(gridcolor="#21262D", title="Turn"),
                    yaxis=dict(gridcolor="#21262D", title="Faithfulness %", range=[0, 105]),
                    yaxis2=dict(overlaying="y", side="right", title="Latency (÷10 ms)"),
                    legend=dict(bgcolor="#161B22", bordercolor="#30363D", borderwidth=1),
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ── Footer ────────────────────────────────────────────────────────────────────

st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center;color:#8B949E;font-size:0.75rem;padding:0.4rem 0;">
  Built by <b style="color:#BC8CFF;">Harshit Maheshwari</b> ·
  LangChain · FAISS · BM25 · GPT-4o-mini · Streamlit ·
  <a href="https://github.com/Harshitmaheshwari10" target="_blank"
     style="color:#58A6FF;text-decoration:none;">GitHub ↗</a>
</div>
""", unsafe_allow_html=True)

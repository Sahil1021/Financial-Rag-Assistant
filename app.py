"""
app.py
------
Streamlit UI for the Financial Research Assistant.
Three tabs:
  1. Ingest  — upload PDFs or paste URLs to build the knowledge base
  2. Query   — ask questions and get grounded, cited answers
  3. About   — architecture overview and usage tips
"""

import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Financial Research Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main theme */
    :root {
        --primary: #0f4c81;
        --accent: #e8a838;
        --bg-card: #f8f9fc;
        --text-muted: #6b7280;
    }
    .main { background-color: #f0f4f9; }
    
    /* Header */
    .rag-header {
        background: linear-gradient(135deg, #0f4c81 0%, #1a6bb5 100%);
        color: white;
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    .rag-header h1 { margin: 0; font-size: 1.8rem; font-weight: 700; }
    .rag-header p  { margin: 0.3rem 0 0; opacity: 0.85; font-size: 0.95rem; }

    /* Answer card */
    .answer-card {
        background: white;
        border-left: 4px solid #0f4c81;
        padding: 1.2rem 1.5rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }

    /* Source pill */
    .source-pill {
        display: inline-block;
        background: #e8f0fe;
        color: #1a6bb5;
        border-radius: 20px;
        padding: 2px 12px;
        font-size: 0.8rem;
        margin: 2px;
        font-weight: 500;
    }

    /* Metric card */
    .metric-box {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    }

    /* Chunk preview */
    .chunk-preview {
        background: #f8f9fc;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.4rem 0;
        font-size: 0.85rem;
        color: #374151;
    }
    
    stButton > button {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="rag-header">
    <h1>📊 Financial Research Assistant</h1>
    <p>RAG-powered analysis over your financial reports and news articles</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar — configuration ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    llm_provider = st.selectbox(
        "LLM Provider",
        ["openai", "ollama"],
        index=0,
        help="OpenAI uses GPT-4o-mini (requires API key). Ollama runs locally (free, needs Ollama installed)."
    )
    os.environ["LLM_PROVIDER"] = llm_provider

    embed_provider = st.selectbox(
        "Embedding Model",
        ["openai", "huggingface"],
        index=0,
        help="OpenAI embeddings are higher quality. HuggingFace runs free on CPU."
    )
    os.environ["EMBEDDING_MODEL"] = embed_provider

    if llm_provider == "openai" or embed_provider == "openai":
        api_key = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key

    if llm_provider == "ollama":
        ollama_model = st.text_input("Ollama Model", value=os.getenv("OLLAMA_MODEL", "llama3"))
        os.environ["OLLAMA_MODEL"] = ollama_model

    top_k = st.slider("Retrieved chunks (k)", min_value=2, max_value=10, value=5,
                      help="How many document chunks to retrieve per query. Higher = more context but slower.")

    st.divider()

    # Index status
    from rag.ingestor import vectorstore_exists, FAISS_INDEX_PATH
    if vectorstore_exists():
        st.success("✅ Vector index loaded")
        if st.button("🗑️ Clear index", use_container_width=True):
            import shutil
            shutil.rmtree(Path(FAISS_INDEX_PATH).parent, ignore_errors=True)
            Path(FAISS_INDEX_PATH).parent.mkdir(exist_ok=True)
            st.rerun()
    else:
        st.warning("⚠️ No index yet — ingest documents first")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_ingest, tab_query, tab_about = st.tabs(["📥 Ingest Documents", "🔍 Query", "ℹ️ About"])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1: INGEST
# ════════════════════════════════════════════════════════════════════════════════
with tab_ingest:
    st.markdown("### Add documents to your knowledge base")
    st.caption("Upload PDF annual reports, earnings releases, or paste news article URLs.")

    col1, col2 = st.columns(2, gap="large")

    # ── PDF upload ────────────────────────────────────────────────────────────
    with col1:
        st.markdown("#### 📄 Upload PDFs")
        uploaded_files = st.file_uploader(
            "Drop PDF files here",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded_files:
            if st.button("⚡ Ingest PDFs", type="primary", use_container_width=True):
                from rag.ingestor import ingest_pdf
                total_chunks = 0
                for uf in uploaded_files:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uf.read())
                        tmp_path = tmp.name
                    with st.spinner(f"Processing {uf.name}..."):
                        try:
                            n = ingest_pdf(tmp_path)
                            total_chunks += n
                            st.success(f"✅ {uf.name} → {n} chunks")
                        except Exception as e:
                            st.error(f"❌ {uf.name}: {e}")
                        finally:
                            os.unlink(tmp_path)
                if total_chunks:
                    st.balloons()
                    st.info(f"📦 Total chunks added: **{total_chunks}**")

    # ── URL ingestion ─────────────────────────────────────────────────────────
    with col2:
        st.markdown("#### 🌐 Ingest from URL")
        st.caption("Paste links to news articles, earnings call transcripts, or financial filings.")
        url_input = st.text_area("One URL per line", height=120, placeholder="https://example.com/earnings-report")

        if st.button("⚡ Ingest URLs", type="primary", use_container_width=True):
            from rag.ingestor import ingest_url
            urls = [u.strip() for u in url_input.strip().splitlines() if u.strip()]
            if not urls:
                st.warning("Please enter at least one URL.")
            else:
                for url in urls:
                    with st.spinner(f"Fetching {url[:60]}..."):
                        try:
                            n = ingest_url(url)
                            st.success(f"✅ {url[:60]}... → {n} chunks")
                        except Exception as e:
                            st.error(f"❌ {url[:60]}...: {e}")

    st.divider()
    st.markdown("#### 💡 Suggested test documents")
    st.markdown("""
    - [Apple 10-K (SEC)](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=AAPL&type=10-K)
    - [Tesla Earnings Releases](https://ir.tesla.com/)
    - [Reuters Financial News](https://www.reuters.com/finance/)
    - Any publicly available annual report PDF
    """)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2: QUERY
# ════════════════════════════════════════════════════════════════════════════════
with tab_query:
    if not vectorstore_exists():
        st.warning("⚠️ Please ingest at least one document first (go to the **Ingest** tab).")
    else:
        st.markdown("### Ask a question about your documents")

        # Example questions
        examples = [
            "What was the revenue growth in the last fiscal year?",
            "What are the key risk factors mentioned?",
            "Summarise the CEO's outlook for the next quarter.",
            "What is the net profit margin?",
            "Are there any mentions of supply chain issues?",
        ]
        st.caption("Try an example:")
        ex_cols = st.columns(len(examples))
        selected_example = None
        for i, ex in enumerate(examples):
            if ex_cols[i].button(ex[:30] + "…", key=f"ex_{i}", use_container_width=True):
                selected_example = ex

        # Query input
        query = st.text_input(
            "Your question",
            value=selected_example or "",
            placeholder="e.g. What were the main revenue drivers this quarter?",
        )

        col_ask, col_k = st.columns([3, 1])
        with col_ask:
            ask_btn = st.button("🔍 Get Answer", type="primary", use_container_width=True, disabled=not query)

        if ask_btn and query:
            with st.spinner("Searching documents and generating answer..."):
                try:
                    from rag.chain import ask
                    result = ask(query, k=top_k)

                    # ── Answer ─────────────────────────────────────────────
                    st.markdown("#### 💬 Answer")
                    st.markdown(f"""<div class="answer-card">{result['answer']}</div>""", unsafe_allow_html=True)

                    # ── Sources ────────────────────────────────────────────
                    sources = result.get("sources", [])
                    if sources:
                        st.markdown("#### 📚 Source Chunks")
                        st.caption(f"{len(sources)} chunks retrieved from your documents:")
                        for i, doc in enumerate(sources):
                            meta = doc.metadata
                            source_label = meta.get("filename") or meta.get("url", "Unknown source")
                            page = meta.get("page", "")
                            page_info = f" · Page {page + 1}" if page != "" else ""

                            with st.expander(f"Source {i+1}: {source_label}{page_info}"):
                                st.markdown(f"""<div class="chunk-preview">{doc.page_content}</div>""",
                                            unsafe_allow_html=True)
                                if meta.get("url"):
                                    st.markdown(f"[Open article]({meta['url']})", unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"Error: {e}")
                    st.info("Check your API key in the sidebar and make sure documents are ingested.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3: ABOUT
# ════════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("### How this works")

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
#### 🏗️ Architecture

```
Documents (PDF / URL)
        ↓
  LangChain Loader
        ↓
  Text Splitter
  (800 chars, 100 overlap)
        ↓
  Embedding Model
  (OpenAI / HuggingFace)
        ↓
  FAISS Vector Index
        ↓
  [User Query]
        ↓
  Embed Query
        ↓
  Similarity Search (top-k)
        ↓
  LLM + RAG Prompt
        ↓
  Grounded Answer + Sources
```
        """)

    with col2:
        st.markdown("""
#### 🧠 Key design decisions

**Chunk size = 800 characters**
Financial text is dense. 800 chars captures a full earnings paragraph without losing context at boundaries.

**Overlap = 100 characters**
Prevents a sentence from being split across two chunks where meaning is lost.

**Temperature = 0.1**
Low temperature keeps the LLM factual and grounded — critical when quoting financial data.

**`return_source_documents = True`**
Every answer shows exactly which chunks it came from, so you can verify against the original.

**`chain_type = "stuff"`**
All retrieved chunks are stuffed into one prompt. Works well for k ≤ 8. For very large corpora, switch to `map_reduce` or `refine`.

#### 🔧 To run locally

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your OpenAI key
streamlit run app.py
```
        """)

    st.divider()
    st.markdown("""
#### 💡 Tips for best results
- Use **specific questions** over vague ones: *"What was Apple's Q4 2023 revenue?"* beats *"Tell me about Apple"*
- For multi-document queries, **ingest all documents first**, then query across the whole corpus
- Increase **k** in the sidebar for broader questions, decrease for precise lookups
- If answers feel wrong, check the **source chunks** — they show exactly what context the LLM saw
    """)
# 🧠 VidyaRAG — Multi-Document Hybrid RAG Engine

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)
![OpenAI](https://img.shields.io/badge/GPT--4o--mini-412991?style=for-the-badge&logo=openai&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-36%20passing-brightgreen?style=for-the-badge)

**Production-grade RAG: FAISS + BM25 hybrid search · RRF fusion · Re-ranking · Citation tracking**

[Architecture](#architecture) · [Setup](#quickstart) · [Deploy](#deployment) · [Tests](#testing)

</div>

---

## ✨ What Makes This Different from a Basic RAG

| Basic RAG | VidyaRAG |
|---|---|
| Single vector similarity search | **Hybrid: FAISS + BM25 in parallel** |
| All retrieved chunks passed to LLM | **Context compression before LLM call** |
| No provenance | **Chunk-level citation tracking** |
| Stateless | **Multi-turn conversation memory** |
| No quality signal | **Faithfulness scoring per answer** |
| Cosine distance ranking | **Cross-encoder style re-ranking** |

---

## 🏗 Architecture

```
                    ┌─────────────────────────┐
                    │      User Query          │
                    └──────────┬──────────────┘
                               │
              ┌────────────────┴────────────────┐
              │                                  │
    ┌─────────▼──────────┐           ┌──────────▼─────────┐
    │   FAISS Vector      │           │   BM25 Okapi        │
    │   (Dense Search)    │           │   (Sparse Search)   │
    │   top-k by cosine   │           │   top-k by TF-IDF   │
    └─────────┬──────────┘           └──────────┬─────────┘
              │                                  │
              └────────────┬─────────────────────┘
                           │
                 ┌─────────▼──────────┐
                 │  RRF Score Fusion   │  ← score = Σ 1/(k + rank)
                 │  + Deduplication    │
                 └─────────┬──────────┘
                           │
                 ┌─────────▼──────────┐
                 │  Cross-Encoder      │  ← overlap, position,
                 │  Re-ranking         │    length, title signals
                 └─────────┬──────────┘
                           │
                 ┌─────────▼──────────┐
                 │  Context Compressor │  ← token budget filter
                 └─────────┬──────────┘
                           │
                 ┌─────────▼──────────┐
                 │  GPT-4o-mini        │  ← augmented prompt +
                 │  Generation         │    conversation history
                 └─────────┬──────────┘
                           │
                 ┌─────────▼──────────┐
                 │  Citation Extractor │  ← maps answer → chunks
                 │  + Faith Score      │
                 └────────────────────┘
```

---

## 📁 Project Structure

```
vidyarag/
├── app.py                    # Streamlit UI (chat, retrieval inspector, history)
├── src/
│   ├── ingestion.py          # Document loader, chunker, metadata enricher
│   ├── retriever.py          # FAISS + BM25 + RRF + Re-ranking
│   └── rag_chain.py          # LangChain chain, memory, citations, faithfulness
├── tests/
│   └── test_vidyarag.py      # 36 pytest tests across all components
├── .streamlit/config.toml    # Dark theme
├── requirements.txt
└── README.md
```

---

## 🚀 Quickstart

```bash
# 1. Clone & setup
git clone https://github.com/Harshitmaheshwari10/vidyarag.git
cd vidyarag
python -m venv venv && source venv/bin/activate

# 2. Install
pip install -r requirements.txt

# 3. Run
streamlit run app.py
```

Open http://localhost:8501 · Enter your OpenAI API key in the sidebar · Upload PDFs · Ask questions.

---

## ☁️ Deployment (Streamlit Cloud — Free)

1. Push to GitHub
2. [share.streamlit.io](https://share.streamlit.io) → New app → select repo → `app.py`
3. Add `OPENAI_API_KEY` in the Secrets section (Settings → Secrets)
4. Deploy → live URL in ~2 minutes

---

## 🧪 Testing

```bash
pip install pytest
pytest tests/ -v
# → 36 passed
```

Tests cover:
- Document ingestion (10 tests): chunking, metadata, hashing, type detection
- Hybrid retriever (9 tests): BM25 scores, RRF fusion, re-ranking, stats
- Context compressor (3 tests): token budget, relevance filter
- RAG chain (10 tests): query, citations, memory, faithfulness, history

---

## 🔬 Key Components Explained

### Reciprocal Rank Fusion (RRF)
```python
score(doc) = Σ  1 / (k + rank_in_list)
```
Combines FAISS and BM25 rankings without requiring score normalization. `k=60` is standard.

### Faithfulness Scoring
Estimates what fraction of the answer is grounded in retrieved context:
```python
faithfulness = |grounded_sentences| / |total_sentences|
```
A sentence is "grounded" if >35% of its meaningful tokens appear in the retrieved context.

### Context Compression
Before the LLM call, chunks are filtered:
- Token budget enforcement (default 3000 tokens)
- Off-topic chunks removed (zero query term overlap + low rank)
- Reduces hallucination and cost

---

## 🧰 Tech Stack

| Component | Technology |
|---|---|
| LLM | GPT-4o-mini (OpenAI) |
| Orchestration | LangChain |
| Dense retrieval | FAISS + OpenAI text-embedding-3-small |
| Sparse retrieval | BM25 Okapi (rank-bm25) |
| Rank fusion | Reciprocal Rank Fusion (custom) |
| Document loading | LangChain PyPDFLoader, TextLoader |
| Chunking | RecursiveCharacterTextSplitter |
| UI | Streamlit |
| Charts | Plotly |
| Testing | pytest + unittest.mock |

---

## 👤 Author

**Harshit Maheshwari** — B.Tech IT · Manipal University Jaipur · GPA 9.28

[![GitHub](https://img.shields.io/badge/GitHub-Harshitmaheshwari10-181717?style=flat&logo=github)](https://github.com/Harshitmaheshwari10)

---

## 📄 License

MIT

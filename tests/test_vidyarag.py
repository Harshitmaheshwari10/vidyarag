"""
VidyaRAG Test Suite
Tests ingestion, hybrid retrieval, RRF fusion, and RAG chain.
Run: pytest tests/test_vidyarag.py -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
import tempfile
import numpy as np
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

from src.ingestion import DocumentIngester, IngestedDocument
from src.retriever import HybridRetriever, RetrievedChunk
from src.rag_chain import RAGChain, ContextCompressor, Citation


# ── Fixtures ──────────────────────────────────────────────────────────────────

SAMPLE_TEXT = """
Introduction to Machine Learning

Machine learning is a subset of artificial intelligence that enables systems
to learn from data without being explicitly programmed. It focuses on developing
algorithms that can access data and use it to learn for themselves.

Types of Machine Learning

There are three main types of machine learning:
1. Supervised Learning - uses labeled training data
2. Unsupervised Learning - finds patterns in unlabeled data
3. Reinforcement Learning - learns through rewards and penalties

Neural Networks

Neural networks are computing systems inspired by the biological neural networks
that constitute animal brains. They consist of layers of interconnected nodes
that process information using connectionist approaches.

Applications

Machine learning is used in many real-world applications including:
- Natural Language Processing (NLP)
- Computer Vision
- Recommendation Systems
- Fraud Detection
- Medical Diagnosis
"""

SAMPLE_TEXT_2 = """
Deep Learning Fundamentals

Deep learning is a subset of machine learning that uses neural networks with
many layers (deep neural networks). These networks can learn representations
of data with multiple levels of abstraction.

Convolutional Neural Networks (CNNs)

CNNs are specialized for processing grid-like data such as images. They use
convolutional layers to automatically learn spatial hierarchies of features.

Transformer Architecture

The transformer architecture revolutionized NLP with its attention mechanism.
Models like BERT and GPT are based on transformers and have achieved
state-of-the-art results on many language tasks.
"""

def make_sample_chunks(text: str, source: str, n_chunks: int = 5) -> list:
    """Create sample Document chunks for testing."""
    chunk_size = len(text) // n_chunks
    chunks = []
    for i in range(n_chunks):
        start = i * chunk_size
        end = start + chunk_size if i < n_chunks - 1 else len(text)
        content = text[start:end].strip()
        if content:
            chunks.append(Document(
                page_content=content,
                metadata={
                    "source": source,
                    "page": i + 1,
                    "chunk_index": i,
                    "total_chunks": n_chunks,
                    "doc_hash": f"hash_{source}",
                    "char_count": len(content),
                    "word_count": len(content.split()),
                    "has_table": False,
                    "has_code": False,
                    "section_title": "",
                }
            ))
    return chunks


# ── Ingestion Tests ───────────────────────────────────────────────────────────

class TestDocumentIngester:
    @pytest.fixture
    def ingester(self):
        return DocumentIngester(chunk_size=300, chunk_overlap=50)

    def test_ingester_initializes(self, ingester):
        assert ingester is not None
        assert ingester.chunk_size == 300
        assert ingester.chunk_overlap == 50

    def test_ingest_txt_file(self, ingester):
        with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", delete=False, encoding="utf-8") as f:
            f.write(SAMPLE_TEXT)
            path = f.name
        try:
            result = ingester.ingest_file(path, "test.txt")
            assert isinstance(result, IngestedDocument)
            assert result.filename == "test.txt"
            assert result.total_chunks > 0
            assert len(result.chunks) > 0
            assert result.doc_hash != ""
        finally:
            os.unlink(path)

    def test_ingest_bytes(self, ingester):
        result = ingester.ingest_bytes(SAMPLE_TEXT.encode(), "sample.txt")
        assert isinstance(result, IngestedDocument)
        assert result.total_chunks > 0

    def test_chunks_have_metadata(self, ingester):
        result = ingester.ingest_bytes(SAMPLE_TEXT.encode(), "meta_test.txt")
        for chunk in result.chunks:
            assert "source" in chunk.metadata
            assert "page" in chunk.metadata
            assert "chunk_index" in chunk.metadata
            assert "word_count" in chunk.metadata
            assert chunk.metadata["source"] == "meta_test.txt"

    def test_chunk_size_respected(self, ingester):
        result = ingester.ingest_bytes(SAMPLE_TEXT.encode(), "size_test.txt")
        for chunk in result.chunks:
            # chunks may be slightly larger due to overlap but should stay reasonable
            assert len(chunk.page_content) <= ingester.chunk_size * 2

    def test_stats_computed(self, ingester):
        result = ingester.ingest_bytes(SAMPLE_TEXT.encode(), "stats.txt")
        stats = result.summary_stats
        assert "total_words" in stats
        assert "num_chunks" in stats
        assert "avg_chunk_size" in stats
        assert stats["total_words"] > 0
        assert stats["num_chunks"] == result.total_chunks

    def test_dedup_hash_consistent(self, ingester):
        r1 = ingester.ingest_bytes(SAMPLE_TEXT.encode(), "file.txt")
        r2 = ingester.ingest_bytes(SAMPLE_TEXT.encode(), "file.txt")
        assert r1.doc_hash == r2.doc_hash

    def test_different_content_different_hash(self, ingester):
        r1 = ingester.ingest_bytes(SAMPLE_TEXT.encode(), "a.txt")
        r2 = ingester.ingest_bytes(SAMPLE_TEXT_2.encode(), "b.txt")
        assert r1.doc_hash != r2.doc_hash

    def test_code_detection(self, ingester):
        code_text = (
            "Machine learning training pipeline example.\n\n"
            "def train_model(X, y):\n"
            "    import numpy as np\n"
            "    from sklearn.linear_model import LogisticRegression\n"
            "    model = LogisticRegression(max_iter=1000)\n"
            "    model.fit(X, y)\n"
            "    return model\n\n"
            "def evaluate(model, X_test, y_test):\n"
            "    predictions = model.predict(X_test)\n"
            "    if len(predictions) > 0:\n"
            "        return predictions\n"
            "    return None\n\n"
            "This function trains a logistic regression model on the given data.\n"
            "It uses numpy and scikit-learn under the hood for computation.\n"
        )
        result = ingester.ingest_bytes(code_text.encode(), "code.txt")
        has_code = any(c.metadata.get("has_code") for c in result.chunks)
        assert has_code

    def test_min_chunk_size_filter(self, ingester):
        result = ingester.ingest_bytes(SAMPLE_TEXT.encode(), "filter.txt")
        for chunk in result.chunks:
            assert len(chunk.page_content.strip()) >= ingester.min_chunk_size

    def test_unsupported_file_raises(self, ingester):
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
            f.write("col1,col2\n1,2\n")
            path = f.name
        try:
            with pytest.raises(ValueError, match="Unsupported file type"):
                ingester.ingest_file(path, "data.csv")
        finally:
            os.unlink(path)


# ── Retriever Tests ───────────────────────────────────────────────────────────

class TestHybridRetriever:
    @pytest.fixture
    def mock_embeddings(self):
        embeddings = MagicMock()
        # Return consistent fake embeddings
        embeddings.embed_documents.return_value = [
            np.random.rand(1536).tolist() for _ in range(10)
        ]
        embeddings.embed_query.return_value = np.random.rand(1536).tolist()
        return embeddings

    @pytest.fixture
    def retriever(self, mock_embeddings):
        return HybridRetriever(
            embeddings=mock_embeddings,
            vector_top_k=5,
            bm25_top_k=5,
            final_top_k=3,
        )

    @pytest.fixture
    def loaded_retriever(self, retriever):
        chunks = make_sample_chunks(SAMPLE_TEXT, "ml_intro.txt", n_chunks=8)
        chunks += make_sample_chunks(SAMPLE_TEXT_2, "deep_learning.txt", n_chunks=6)
        with patch.object(retriever, '_vector_retrieve', return_value=[
            (c, 0.9 - i * 0.1) for i, c in enumerate(chunks[:5])
        ]):
            retriever.bm25_index = None  # will rebuild
            retriever.all_chunks = chunks
            from rank_bm25 import BM25Okapi
            retriever.tokenized_corpus = [retriever._tokenize(c.page_content) for c in chunks]
            retriever.bm25_index = BM25Okapi(retriever.tokenized_corpus)
        return retriever

    def test_retriever_initializes(self, retriever):
        assert retriever is not None
        assert retriever.final_top_k == 3

    def test_tokenize_removes_stopwords(self, retriever):
        tokens = retriever._tokenize("the quick brown fox and the lazy dog")
        assert "the" not in tokens
        assert "and" not in tokens
        assert "quick" in tokens or "brown" in tokens

    def test_tokenize_lowercases(self, retriever):
        tokens = retriever._tokenize("Machine Learning NLP")
        assert all(t == t.lower() for t in tokens)

    def test_bm25_retrieve_returns_results(self, loaded_retriever):
        results = loaded_retriever._bm25_retrieve("machine learning algorithms", None)
        assert isinstance(results, list)
        assert len(results) > 0

    def test_bm25_scores_positive(self, loaded_retriever):
        results = loaded_retriever._bm25_retrieve("neural networks deep learning", None)
        for doc, score in results:
            assert score >= 0

    def test_rrf_fusion_merges_lists(self, retriever):
        chunks = make_sample_chunks(SAMPLE_TEXT, "test.txt", 6)
        vector_results = [(chunks[i], 0.9 - i * 0.1) for i in range(4)]
        bm25_results = [(chunks[i + 2], 5.0 - i * 0.5) for i in range(4)]
        fused = retriever._reciprocal_rank_fusion(vector_results, bm25_results)
        assert isinstance(fused, list)
        assert len(fused) > 0

    def test_rrf_scores_decreasing(self, retriever):
        chunks = make_sample_chunks(SAMPLE_TEXT, "test.txt", 8)
        vector_results = [(chunks[i], 0.9 - i * 0.1) for i in range(6)]
        bm25_results = [(chunks[i], 5.0 - i * 0.5) for i in range(6)]
        fused = retriever._reciprocal_rank_fusion(vector_results, bm25_results)
        scores = [c.rrf_score for c in fused]
        assert scores == sorted(scores, reverse=True)

    def test_hybrid_chunks_get_hybrid_method(self, retriever):
        chunks = make_sample_chunks(SAMPLE_TEXT, "test.txt", 4)
        # Same chunk in both lists → should be "hybrid"
        vector_results = [(chunks[0], 0.9), (chunks[1], 0.8)]
        bm25_results = [(chunks[0], 5.0), (chunks[2], 4.0)]
        fused = retriever._reciprocal_rank_fusion(vector_results, bm25_results)
        hybrid = next(c for c in fused if c.rrf_score == max(f.rrf_score for f in fused))
        assert hybrid.retrieval_method == "hybrid"

    def test_rerank_assigns_scores(self, retriever):
        chunks = make_sample_chunks(SAMPLE_TEXT, "test.txt", 5)
        candidates = [
            RetrievedChunk(document=c, vector_rank=i+1, bm25_rank=None,
                           rrf_score=0.9-i*0.1, rerank_score=None, final_rank=0,
                           retrieval_method="vector")
            for i, c in enumerate(chunks)
        ]
        reranked = retriever._rerank("machine learning neural network", candidates)
        assert all(c.rerank_score is not None for c in reranked)
        assert all(c.rerank_score >= 0 for c in reranked)

    def test_rerank_assigns_final_rank(self, retriever):
        chunks = make_sample_chunks(SAMPLE_TEXT, "test.txt", 4)
        candidates = [
            RetrievedChunk(document=c, vector_rank=i+1, bm25_rank=None,
                           rrf_score=0.8, rerank_score=None, final_rank=0,
                           retrieval_method="vector")
            for i, c in enumerate(chunks)
        ]
        reranked = retriever._rerank("query", candidates)
        ranks = [c.final_rank for c in reranked]
        assert sorted(ranks) == list(range(1, len(chunks) + 1))

    def test_get_index_stats(self, loaded_retriever):
        stats = loaded_retriever.get_index_stats()
        assert "total_chunks" in stats
        assert "unique_sources" in stats
        assert stats["total_chunks"] > 0


# ── Context Compressor Tests ──────────────────────────────────────────────────

class TestContextCompressor:
    @pytest.fixture
    def compressor(self):
        return ContextCompressor()

    def make_chunks(self, texts, source="test.txt"):
        result = []
        for i, text in enumerate(texts):
            doc = Document(
                page_content=text,
                metadata={"source": source, "page": i+1, "chunk_index": i,
                          "word_count": len(text.split())}
            )
            result.append(RetrievedChunk(
                document=doc, vector_rank=i+1, bm25_rank=None,
                rrf_score=0.9-i*0.05, rerank_score=0.8-i*0.05,
                final_rank=i+1, retrieval_method="hybrid"
            ))
        return result

    def test_compress_returns_subset(self, compressor):
        texts = [SAMPLE_TEXT[i*100:(i+1)*100] for i in range(8)]
        chunks = self.make_chunks(texts)
        compressed = compressor.compress("machine learning", chunks, max_tokens=200)
        assert len(compressed) <= len(chunks)

    def test_compress_respects_token_budget(self, compressor):
        texts = [SAMPLE_TEXT[i*200:(i+1)*200] for i in range(10)]
        chunks = self.make_chunks(texts)
        compressed = compressor.compress("neural networks", chunks, max_tokens=100)
        total_chars = sum(len(c.document.page_content) for c in compressed)
        assert total_chars <= 100 * 4 * 2  # generous bound

    def test_compress_returns_at_least_one(self, compressor):
        chunks = self.make_chunks(["Machine learning is important for AI research."])
        compressed = compressor.compress("machine learning", chunks, max_tokens=50)
        assert len(compressed) >= 1


# ── RAG Chain Tests ───────────────────────────────────────────────────────────

class TestRAGChain:
    @pytest.fixture
    def mock_llm(self):
        llm = MagicMock()
        response = MagicMock()
        response.content = (
            "Machine learning enables systems to learn from data. "
            "[Source: ml_intro.txt, Page 1] "
            "Neural networks are inspired by biological brains. "
            "[Source: ml_intro.txt, Page 3]"
        )
        response.response_metadata = {"token_usage": {"prompt_tokens": 100, "completion_tokens": 50}}
        response.model_name = "gpt-4o-mini"
        llm.invoke.return_value = response
        llm.model_name = "gpt-4o-mini"
        return llm

    @pytest.fixture
    def rag_chain(self, mock_llm):
        return RAGChain(llm=mock_llm, max_history_turns=4)

    @pytest.fixture
    def sample_retrieved(self):
        chunks = make_sample_chunks(SAMPLE_TEXT, "ml_intro.txt", 5)
        return [
            RetrievedChunk(
                document=c, vector_rank=i+1, bm25_rank=i+1,
                rrf_score=0.9-i*0.05, rerank_score=0.8-i*0.05,
                final_rank=i+1, retrieval_method="hybrid"
            )
            for i, c in enumerate(chunks)
        ]

    def test_chain_initializes(self, rag_chain):
        assert rag_chain is not None
        assert rag_chain.max_history_turns == 4
        assert len(rag_chain.conversation_history) == 0

    def test_query_returns_response(self, rag_chain, sample_retrieved):
        response = rag_chain.query("What is machine learning?", sample_retrieved)
        assert response is not None
        assert isinstance(response.answer, str)
        assert len(response.answer) > 0

    def test_response_has_faithfulness(self, rag_chain, sample_retrieved):
        response = rag_chain.query("What is machine learning?", sample_retrieved)
        assert 0.0 <= response.faithfulness_score <= 1.0

    def test_response_has_latency(self, rag_chain, sample_retrieved):
        response = rag_chain.query("What is machine learning?", sample_retrieved)
        assert response.latency_ms >= 0

    def test_citations_extracted(self, rag_chain, sample_retrieved):
        response = rag_chain.query("What is machine learning?", sample_retrieved)
        assert isinstance(response.citations, list)

    def test_conversation_history_grows(self, rag_chain, sample_retrieved):
        rag_chain.query("Question 1", sample_retrieved)
        rag_chain.query("Question 2", sample_retrieved)
        assert len(rag_chain.conversation_history) == 2

    def test_history_capped_at_max(self, rag_chain, sample_retrieved):
        for i in range(6):
            rag_chain.query(f"Question {i}", sample_retrieved)
        assert len(rag_chain.conversation_history) <= rag_chain.max_history_turns

    def test_clear_history(self, rag_chain, sample_retrieved):
        rag_chain.query("Question", sample_retrieved)
        rag_chain.clear_history()
        assert len(rag_chain.conversation_history) == 0

    def test_faithfulness_score_bounds(self, rag_chain, sample_retrieved):
        for _ in range(3):
            response = rag_chain.query("Tell me about learning", sample_retrieved)
            assert 0.0 <= response.faithfulness_score <= 1.0

    def test_context_string_built(self, rag_chain, sample_retrieved):
        context = rag_chain._build_context_string(sample_retrieved[:3])
        assert "CHUNK" in context
        assert "ml_intro.txt" in context

    def test_get_history_summary(self, rag_chain, sample_retrieved):
        rag_chain.query("What is ML?", sample_retrieved)
        summary = rag_chain.get_history_summary()
        assert len(summary) == 1
        assert "query" in summary[0]
        assert "faithfulness" in summary[0]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

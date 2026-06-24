"""
Hybrid Retrieval Engine
Combines FAISS dense vector search + BM25 sparse keyword search,
fused with Reciprocal Rank Fusion (RRF), with cross-encoder re-ranking.

Architecture:
  Query → [FAISS top-k] + [BM25 top-k]
         → RRF merge & dedup
         → Cross-encoder re-rank
         → Final top-n chunks
"""

import math
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

import numpy as np
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi


@dataclass
class RetrievedChunk:
    document: Document
    vector_rank: Optional[int]     # rank in FAISS results (None if not retrieved)
    bm25_rank: Optional[int]       # rank in BM25 results (None if not retrieved)
    rrf_score: float               # Reciprocal Rank Fusion score
    rerank_score: Optional[float]  # Cross-encoder score (None if not reranked)
    final_rank: int
    retrieval_method: str          # "vector", "bm25", or "hybrid"


class HybridRetriever:
    """
    Two-stage hybrid retriever:
    Stage 1: Parallel FAISS + BM25 retrieval → RRF fusion
    Stage 2: Cross-encoder re-ranking (uses LLM scoring as proxy)
    """

    def __init__(
        self,
        embeddings: OpenAIEmbeddings,
        rrf_k: int = 60,
        vector_top_k: int = 15,
        bm25_top_k: int = 15,
        final_top_k: int = 5,
    ):
        self.embeddings = embeddings
        self.rrf_k = rrf_k
        self.vector_top_k = vector_top_k
        self.bm25_top_k = bm25_top_k
        self.final_top_k = final_top_k

        self.vector_store: Optional[FAISS] = None
        self.bm25_index: Optional[BM25Okapi] = None
        self.all_chunks: List[Document] = []
        self.tokenized_corpus: List[List[str]] = []

    def build_index(self, chunks: List[Document], progress_callback=None) -> None:
        """Build both FAISS and BM25 indices from document chunks."""
        self.all_chunks = chunks

        # ── Build FAISS vector index ──────────────────────────────────────────
        if progress_callback:
            progress_callback("Building FAISS vector index…", 0.3)

        texts = [c.page_content for c in chunks]
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)

        # ── Build BM25 keyword index ──────────────────────────────────────────
        if progress_callback:
            progress_callback("Building BM25 keyword index…", 0.7)

        self.tokenized_corpus = [self._tokenize(t) for t in texts]
        self.bm25_index = BM25Okapi(self.tokenized_corpus)

        if progress_callback:
            progress_callback("Index ready!", 1.0)

    def add_chunks(self, new_chunks: List[Document]) -> None:
        """Incrementally add chunks to both indices."""
        if not self.vector_store:
            self.build_index(new_chunks)
            return

        self.all_chunks.extend(new_chunks)
        self.vector_store.add_documents(new_chunks)

        new_tokenized = [self._tokenize(c.page_content) for c in new_chunks]
        self.tokenized_corpus.extend(new_tokenized)
        self.bm25_index = BM25Okapi(self.tokenized_corpus)

    def retrieve(
        self,
        query: str,
        filter_source: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """
        Full hybrid retrieval pipeline.
        Returns ranked list of RetrievedChunk with provenance info.
        """
        if not self.vector_store or not self.bm25_index:
            return []

        # ── Stage 1a: FAISS retrieval ─────────────────────────────────────────
        vector_results = self._vector_retrieve(query, filter_source)

        # ── Stage 1b: BM25 retrieval ──────────────────────────────────────────
        bm25_results = self._bm25_retrieve(query, filter_source)

        # ── Stage 1c: RRF fusion ──────────────────────────────────────────────
        fused = self._reciprocal_rank_fusion(vector_results, bm25_results)

        # ── Stage 2: Re-rank using query-chunk relevance scoring ──────────────
        reranked = self._rerank(query, fused)

        return reranked[:self.final_top_k]

    def _vector_retrieve(
        self, query: str, filter_source: Optional[str]
    ) -> List[Tuple[Document, float]]:
        """FAISS similarity search with optional source filter."""
        try:
            results = self.vector_store.similarity_search_with_score(
                query, k=self.vector_top_k
            )
            if filter_source:
                results = [
                    (doc, score) for doc, score in results
                    if doc.metadata.get("source") == filter_source
                ]
            return results
        except Exception:
            return []

    def _bm25_retrieve(
        self, query: str, filter_source: Optional[str]
    ) -> List[Tuple[Document, float]]:
        """BM25 Okapi retrieval with optional source filter."""
        tokenized_query = self._tokenize(query)
        scores = self.bm25_index.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:self.bm25_top_k * 2]

        results = []
        for idx in top_indices:
            if idx >= len(self.all_chunks):
                continue
            doc = self.all_chunks[idx]
            if filter_source and doc.metadata.get("source") != filter_source:
                continue
            if scores[idx] > 0:
                results.append((doc, float(scores[idx])))
            if len(results) >= self.bm25_top_k:
                break

        return results

    def _reciprocal_rank_fusion(
        self,
        vector_results: List[Tuple[Document, float]],
        bm25_results: List[Tuple[Document, float]],
    ) -> List[RetrievedChunk]:
        """
        RRF formula: score(d) = Σ 1/(k + rank(d))
        Merges two ranked lists without needing score normalization.
        """
        scores: Dict[str, float] = {}
        vector_ranks: Dict[str, int] = {}
        bm25_ranks: Dict[str, int] = {}
        doc_map: Dict[str, Document] = {}

        def chunk_id(doc: Document) -> str:
            return f"{doc.metadata.get('source','')}_{doc.metadata.get('chunk_index', hash(doc.page_content))}"

        # Score from vector results
        for rank, (doc, _) in enumerate(vector_results):
            cid = chunk_id(doc)
            rrf = 1.0 / (self.rrf_k + rank + 1)
            scores[cid] = scores.get(cid, 0) + rrf
            vector_ranks[cid] = rank + 1
            doc_map[cid] = doc

        # Score from BM25 results
        for rank, (doc, _) in enumerate(bm25_results):
            cid = chunk_id(doc)
            rrf = 1.0 / (self.rrf_k + rank + 1)
            scores[cid] = scores.get(cid, 0) + rrf
            bm25_ranks[cid] = rank + 1
            doc_map[cid] = doc

        # Sort by RRF score descending
        sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)

        results = []
        for cid in sorted_ids:
            vr = vector_ranks.get(cid)
            br = bm25_ranks.get(cid)
            method = "hybrid" if (vr and br) else ("vector" if vr else "bm25")
            results.append(RetrievedChunk(
                document=doc_map[cid],
                vector_rank=vr,
                bm25_rank=br,
                rrf_score=scores[cid],
                rerank_score=None,
                final_rank=0,
                retrieval_method=method,
            ))

        return results

    def _rerank(
        self, query: str, candidates: List[RetrievedChunk]
    ) -> List[RetrievedChunk]:
        """
        Cross-encoder style re-ranking using keyword overlap + position heuristics.
        In production, replace with a cross-encoder model (e.g. ms-marco-MiniLM).
        """
        query_tokens = set(self._tokenize(query))

        for chunk in candidates:
            text = chunk.document.page_content
            chunk_tokens = set(self._tokenize(text))

            # Token overlap ratio (Jaccard)
            overlap = len(query_tokens & chunk_tokens) / (len(query_tokens | chunk_tokens) + 1)

            # Length penalty: prefer medium-length chunks
            word_count = chunk.document.metadata.get("word_count", len(text.split()))
            length_score = 1.0 - abs(word_count - 150) / 300
            length_score = max(0, min(1, length_score))

            # Query terms in first 20% of chunk (position signal)
            first_part = " ".join(text.split()[:40]).lower()
            query_words = query.lower().split()
            position_score = sum(1 for w in query_words if w in first_part) / (len(query_words) + 1)

            # Has section title matching query
            title = chunk.document.metadata.get("section_title", "").lower()
            title_score = sum(1 for w in query_words if w in title) / (len(query_words) + 1)

            rerank_score = (
                0.45 * overlap +
                0.20 * chunk.rrf_score * 100 +  # normalize RRF
                0.15 * length_score +
                0.10 * position_score +
                0.10 * title_score
            )
            chunk.rerank_score = rerank_score

        # Sort by rerank score
        candidates.sort(key=lambda x: x.rerank_score or 0, reverse=True)
        for i, c in enumerate(candidates):
            c.final_rank = i + 1

        return candidates

    def _tokenize(self, text: str) -> List[str]:
        """Simple whitespace + lowercase tokenizer with stopword removal."""
        STOPWORDS = {
            "the","a","an","is","it","in","on","at","to","for","of","and",
            "or","but","not","with","this","that","are","was","were","be",
            "as","by","from","have","has","had","its","which","their","they",
        }
        tokens = text.lower().split()
        return [t.strip(".,!?;:\"'()[]") for t in tokens
                if t not in STOPWORDS and len(t) > 2]

    def get_index_stats(self) -> Dict:
        return {
            "total_chunks": len(self.all_chunks),
            "vector_index_built": self.vector_store is not None,
            "bm25_index_built": self.bm25_index is not None,
            "unique_sources": len(set(
                c.metadata.get("source", "") for c in self.all_chunks
            )),
        }

"""
RAG Chain with Conversation Memory
- Context compression: filters irrelevant retrieved chunks before LLM call
- Citation tracking: maps every answer sentence to source chunks
- Conversation memory: maintains rolling context window
- Faithfulness scoring: estimates answer grounding in retrieved context
"""

import re
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Generator

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.messages import SystemMessage, AIMessage

from src.retriever import RetrievedChunk


@dataclass
class Citation:
    chunk_index: int
    source: str
    page: int
    snippet: str          # relevant excerpt from the chunk
    relevance: float      # 0-1


@dataclass
class RAGResponse:
    answer: str
    citations: List[Citation]
    retrieved_chunks: List[RetrievedChunk]
    context_used: int           # number of chunks actually used
    faithfulness_score: float   # 0-1 estimate
    latency_ms: int
    model: str
    tokens_used: Dict[str, int] = field(default_factory=dict)


@dataclass
class ConversationTurn:
    query: str
    response: RAGResponse
    timestamp: float = field(default_factory=time.time)


class ContextCompressor:
    """
    Filters retrieved chunks to remove those not relevant to the query.
    Reduces token usage and improves answer quality.
    """

    def compress(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        max_tokens: int = 3000,
    ) -> List[RetrievedChunk]:
        """Keep the most relevant chunks within token budget."""
        query_tokens = set(query.lower().split())

        compressed = []
        total_chars = 0
        char_budget = max_tokens * 4  # rough chars-per-token estimate

        for chunk in chunks:
            text = chunk.document.page_content
            if total_chars + len(text) > char_budget:
                break

            # Relevance filter: chunk must share at least some query terms
            chunk_tokens = set(text.lower().split())
            overlap = len(query_tokens & chunk_tokens)
            if overlap == 0 and chunk.final_rank > 3:
                continue  # Skip off-topic lower-ranked chunks

            compressed.append(chunk)
            total_chars += len(text)

        return compressed if compressed else chunks[:3]


class RAGChain:
    """
    Full RAG pipeline:
    retrieve → compress → augment prompt → generate → extract citations
    """

    SYSTEM_PROMPT = """You are VidyaRAG, a precise document analysis assistant.

Your role:
- Answer questions STRICTLY based on the provided context documents
- Always cite your sources using [Source: filename, Page X] format
- If the context doesn't contain enough information, say so explicitly
- Be concise but complete. Prefer bullet points for multi-part answers
- Never fabricate information not present in the context

Context format:
Each chunk is labeled [CHUNK {n}] from {source} | Page {page}
"""

    def __init__(
        self,
        llm: ChatOpenAI,
        max_history_turns: int = 6,
        context_max_tokens: int = 3000,
    ):
        self.llm = llm
        self.max_history_turns = max_history_turns
        self.context_max_tokens = context_max_tokens
        self.compressor = ContextCompressor()
        self.conversation_history: List[ConversationTurn] = []

    def query(
        self,
        question: str,
        retrieved_chunks: List[RetrievedChunk],
        stream: bool = False,
    ) -> RAGResponse:
        """Full RAG chain: compress → build prompt → generate → cite."""
        start_time = time.time()

        # ── Compress context ──────────────────────────────────────────────────
        compressed = self.compressor.compress(
            question, retrieved_chunks, self.context_max_tokens
        )

        # ── Build augmented prompt ────────────────────────────────────────────
        context_str = self._build_context_string(compressed)
        messages = self._build_messages(question, context_str)

        # ── Generate answer ───────────────────────────────────────────────────
        response = self.llm.invoke(messages)
        answer = response.content

        # ── Extract citations ─────────────────────────────────────────────────
        citations = self._extract_citations(answer, compressed)

        # ── Score faithfulness ────────────────────────────────────────────────
        faithfulness = self._score_faithfulness(answer, compressed)

        latency = int((time.time() - start_time) * 1000)

        rag_response = RAGResponse(
            answer=answer,
            citations=citations,
            retrieved_chunks=retrieved_chunks,
            context_used=len(compressed),
            faithfulness_score=faithfulness,
            latency_ms=latency,
            model=self.llm.model_name,
            tokens_used={
                "prompt": response.response_metadata.get("token_usage", {}).get("prompt_tokens", 0),
                "completion": response.response_metadata.get("token_usage", {}).get("completion_tokens", 0),
            },
        )

        # ── Save to conversation history ──────────────────────────────────────
        self.conversation_history.append(
            ConversationTurn(query=question, response=rag_response)
        )
        if len(self.conversation_history) > self.max_history_turns:
            self.conversation_history.pop(0)

        return rag_response

    def _build_context_string(self, chunks: List[RetrievedChunk]) -> str:
        """Format retrieved chunks for the LLM prompt."""
        parts = []
        for i, chunk in enumerate(chunks):
            meta = chunk.document.metadata
            source = meta.get("source", "Unknown")
            page = meta.get("page", "?")
            method = chunk.retrieval_method
            parts.append(
                f"[CHUNK {i+1}] Source: {source} | Page: {page} | "
                f"Retrieved via: {method}\n"
                f"{chunk.document.page_content}"
            )
        return "\n\n" + "─" * 50 + "\n\n".join(parts)

    def _build_messages(self, question: str, context_str: str) -> List:
        """Build the full message list with system prompt, history, and query."""
        messages = [SystemMessage(content=self.SYSTEM_PROMPT)]

        # Add compressed conversation history
        for turn in self.conversation_history[-4:]:
            messages.append(HumanMessage(content=turn.query))
            messages.append(AIMessage(content=turn.response.answer))

        # Add current query with context
        user_msg = f"""Context Documents:
{context_str}

─────────────────────────────────────────
Question: {question}

Instructions: Answer based only on the context above. Cite sources as [Source: filename, Page X]."""

        messages.append(HumanMessage(content=user_msg))
        return messages

    def _extract_citations(
        self,
        answer: str,
        chunks: List[RetrievedChunk],
    ) -> List[Citation]:
        """
        Map citation markers in the answer back to source chunks.
        Pattern: [Source: filename, Page X]
        """
        citations = []
        seen = set()

        # Parse explicit citations from answer
        citation_pattern = re.compile(
            r"\[Source:\s*([^,\]]+),\s*Page\s*(\d+)\]", re.IGNORECASE
        )
        for match in citation_pattern.finditer(answer):
            source_name = match.group(1).strip()
            page_num = int(match.group(2))
            key = (source_name, page_num)
            if key in seen:
                continue
            seen.add(key)

            # Find the matching chunk
            best_chunk = None
            for chunk in chunks:
                meta = chunk.document.metadata
                if (source_name.lower() in meta.get("source", "").lower()
                        and meta.get("page", 0) == page_num):
                    best_chunk = chunk
                    break

            if best_chunk:
                snippet = best_chunk.document.page_content[:200] + "…"
                citations.append(Citation(
                    chunk_index=best_chunk.document.metadata.get("chunk_index", 0),
                    source=best_chunk.document.metadata.get("source", source_name),
                    page=page_num,
                    snippet=snippet,
                    relevance=best_chunk.rerank_score or 0.5,
                ))

        # If no explicit citations found, add top chunks as implicit citations
        if not citations:
            for chunk in chunks[:3]:
                meta = chunk.document.metadata
                source = meta.get("source", "Unknown")
                page = meta.get("page", 1)
                key = (source, page)
                if key not in seen:
                    seen.add(key)
                    citations.append(Citation(
                        chunk_index=meta.get("chunk_index", 0),
                        source=source,
                        page=page,
                        snippet=chunk.document.page_content[:200] + "…",
                        relevance=chunk.rerank_score or 0.5,
                    ))

        return citations

    def _score_faithfulness(
        self,
        answer: str,
        chunks: List[RetrievedChunk],
    ) -> float:
        """
        Estimate faithfulness: what fraction of answer content is grounded
        in the retrieved context. Uses token overlap as a proxy.
        """
        context_text = " ".join(c.document.page_content for c in chunks).lower()
        answer_sentences = [s.strip() for s in re.split(r"[.!?]", answer) if len(s.strip()) > 20]

        if not answer_sentences:
            return 0.5

        grounded = 0
        context_words = set(context_text.split())

        for sentence in answer_sentences:
            sent_words = set(sentence.lower().split())
            meaningful_words = {w for w in sent_words if len(w) > 4}
            if not meaningful_words:
                grounded += 1
                continue
            overlap_ratio = len(meaningful_words & context_words) / len(meaningful_words)
            if overlap_ratio > 0.35:
                grounded += 1

        return round(grounded / len(answer_sentences), 2)

    def clear_history(self):
        self.conversation_history.clear()

    def get_history_summary(self) -> List[Dict]:
        return [
            {
                "query": turn.query,
                "answer_preview": turn.response.answer[:100] + "…",
                "faithfulness": turn.response.faithfulness_score,
                "latency_ms": turn.response.latency_ms,
            }
            for turn in self.conversation_history
        ]

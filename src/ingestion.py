"""
Document Ingestion Pipeline
Handles PDF/TXT loading, intelligent chunking, and metadata extraction.
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


@dataclass
class ChunkMetadata:
    source: str
    page: int
    chunk_index: int
    total_chunks: int
    doc_hash: str
    char_count: int
    word_count: int
    has_table: bool = False
    has_code: bool = False
    section_title: str = ""


@dataclass
class IngestedDocument:
    filename: str
    doc_hash: str
    total_pages: int
    total_chunks: int
    chunks: List[Document]
    summary_stats: Dict = field(default_factory=dict)


class DocumentIngester:
    """
    Intelligent document ingestion with:
    - Semantic-aware chunking (respects sentence/paragraph boundaries)
    - Metadata enrichment per chunk
    - Deduplication via content hashing
    - Table and code block detection
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        min_chunk_size: int = 100,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        )

    def ingest_file(self, file_path: str, filename: str) -> IngestedDocument:
        """Main ingestion entry point for a single file."""
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            raw_docs = self._load_pdf(file_path)
        elif suffix in [".txt", ".md"]:
            raw_docs = self._load_text(file_path)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        # Compute document hash for deduplication
        full_text = " ".join(d.page_content for d in raw_docs)
        doc_hash = hashlib.sha256(full_text.encode()).hexdigest()[:12]

        # Split into chunks
        chunks = self.splitter.split_documents(raw_docs)

        # Filter tiny chunks
        chunks = [c for c in chunks if len(c.page_content.strip()) >= self.min_chunk_size]

        # Enrich metadata
        enriched = self._enrich_chunks(chunks, filename, doc_hash)

        # Build stats
        stats = self._compute_stats(enriched, full_text)

        return IngestedDocument(
            filename=filename,
            doc_hash=doc_hash,
            total_pages=max((d.metadata.get("page", 0) for d in raw_docs), default=1) + 1,
            total_chunks=len(enriched),
            chunks=enriched,
            summary_stats=stats,
        )

    def ingest_bytes(self, file_bytes: bytes, filename: str) -> IngestedDocument:
        """Ingest from in-memory bytes (for Streamlit uploads)."""
        import tempfile, os
        suffix = Path(filename).suffix.lower()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        try:
            return self.ingest_file(tmp_path, filename)
        finally:
            os.unlink(tmp_path)

    def _load_pdf(self, path: str) -> List[Document]:
        loader = PyPDFLoader(path)
        docs = loader.load()
        # Clean up common PDF artifacts
        for doc in docs:
            doc.page_content = self._clean_text(doc.page_content)
        return docs

    def _load_text(self, path: str) -> List[Document]:
        loader = TextLoader(path, encoding="utf-8")
        docs = loader.load()
        for doc in docs:
            doc.page_content = self._clean_text(doc.page_content)
            doc.metadata["page"] = 0
        return docs

    def _clean_text(self, text: str) -> str:
        """Remove common PDF noise while preserving structure."""
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)
        # Remove lone page numbers (e.g., "\n42\n")
        text = re.sub(r"\n\s*\d{1,4}\s*\n", "\n", text)
        # Remove repeated dashes/underscores (table borders)
        text = re.sub(r"[-_]{4,}", "", text)
        return text.strip()

    def _enrich_chunks(
        self, chunks: List[Document], filename: str, doc_hash: str
    ) -> List[Document]:
        """Add rich metadata to every chunk."""
        total = len(chunks)
        enriched = []

        for i, chunk in enumerate(chunks):
            text = chunk.page_content
            page = chunk.metadata.get("page", 0)
            if isinstance(page, float):
                page = int(page)

            # Detect special content types
            has_table = self._detect_table(text)
            has_code = self._detect_code(text)
            section_title = self._extract_section_title(text)

            chunk.metadata.update({
                "source": filename,
                "page": page + 1,  # 1-indexed for display
                "chunk_index": i,
                "total_chunks": total,
                "doc_hash": doc_hash,
                "char_count": len(text),
                "word_count": len(text.split()),
                "has_table": has_table,
                "has_code": has_code,
                "section_title": section_title,
            })
            enriched.append(chunk)

        return enriched

    def _detect_table(self, text: str) -> bool:
        """Heuristic: multiple lines with pipe chars or consistent spacing."""
        lines = text.split("\n")
        pipe_lines = sum(1 for l in lines if "|" in l)
        return pipe_lines >= 2

    def _detect_code(self, text: str) -> bool:
        """Heuristic: code-like content."""
        code_markers = ["def ", "class ", "import ", "```", "    if ", "return ", "    for "]
        return any(m in text for m in code_markers)

    def _extract_section_title(self, text: str) -> str:
        """Try to find a section heading in the chunk."""
        lines = text.strip().split("\n")
        for line in lines[:3]:
            line = line.strip()
            # Matches: "1. Introduction", "## Overview", "CHAPTER 3", etc.
            if re.match(r"^(#{1,4}|[0-9]+\.|[A-Z][A-Z\s]{4,}).*$", line):
                return line[:60]
        return ""

    def _compute_stats(self, chunks: List[Document], full_text: str) -> Dict:
        char_counts = [c.metadata.get("char_count", 0) for c in chunks]
        return {
            "total_words": len(full_text.split()),
            "total_chars": len(full_text),
            "num_chunks": len(chunks),
            "avg_chunk_size": int(np.mean(char_counts)) if char_counts else 0,
            "chunks_with_tables": sum(1 for c in chunks if c.metadata.get("has_table")),
            "chunks_with_code": sum(1 for c in chunks if c.metadata.get("has_code")),
        }

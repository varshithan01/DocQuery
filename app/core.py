from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    filename: str
    page: int | None
    chunk_index: int
    file_hash: str


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    text: str
    filename: str
    page: int | None
    score: float = 0.0
    vector_distance: float | None = None


def split_text(text: str, filename: str, file_hash: str, size: int, overlap: int,
               page: int | None = None) -> list[DocumentChunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    chunks: list[DocumentChunk] = []
    start = 0
    while start < len(normalized):
        end = min(start + size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        part = normalized[start:end].strip()
        if part:
            chunks.append(DocumentChunk(part, filename, page, len(chunks), file_hash))
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


def reciprocal_rank_fusion(*rankings: Iterable[str], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, document_id in enumerate(ranking, 1):
            scores[document_id] = scores.get(document_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
    "was", "were", "what", "when", "where", "which", "who", "with",
}
_CITATION_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def citation_errors(answer: str, sources: list[RetrievedChunk]) -> list[str]:
    """Reject missing/unknown citations and claims with little lexical source support."""
    errors: list[str] = []
    sentences = [part.strip() for part in _SENTENCE_RE.split(answer) if part.strip()]
    cited_any = False
    for sentence in sentences:
        numbers = [int(number) for number in _CITATION_RE.findall(sentence)]
        if not numbers:
            if sentence.lower() not in {"i don't know based on the provided documents.",
                                         "i could not find that in the provided documents."}:
                errors.append(f"Sentence lacks a citation: {sentence}")
            continue
        cited_any = True
        for number in numbers:
            if number < 1 or number > len(sources):
                errors.append(f"Citation [{number}] does not match a retrieved source.")
                continue
            claim_tokens = set(_content_tokens(_CITATION_RE.sub("", sentence)))
            source_tokens = set(_content_tokens(sources[number - 1].text))
            if claim_tokens and len(claim_tokens & source_tokens) / len(claim_tokens) < 0.2:
                errors.append(f"Citation [{number}] does not lexically support: {sentence}")
    if not cited_any and sentences:
        errors.append("The answer has no valid citations.")
    return errors


def _content_tokens(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9]+", text.lower())
            if len(token) > 2 and token not in _STOP_WORDS]


def parse_document(data: bytes, filename: str) -> tuple[str, list[tuple[int | None, str]]]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        import io

        reader = PdfReader(io.BytesIO(data))
        pages = [(number, page.extract_text() or "")
                 for number, page in enumerate(reader.pages, 1)]
        if not any(text.strip() for _, text in pages):
            raise ValueError("This PDF contains no extractable text (scanned PDFs need OCR).")
        return suffix, pages
    if suffix in {".txt", ".md"}:
        try:
            return suffix, [(None, data.decode("utf-8-sig"))]
        except UnicodeDecodeError as exc:
            raise ValueError("Text documents must be UTF-8 encoded.") from exc
    raise ValueError("Unsupported file type. Upload a PDF, TXT, or MD file.")


class DocumentStore:
    """Persistent Chroma collection with a BM25 index reconstructed from stored chunks."""

    def __init__(self, data_dir: str, embedding_model: str, reranker_model: str) -> None:
        import chromadb
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self._lock = threading.RLock()
        self._client = chromadb.PersistentClient(path=str(Path(data_dir) / "chroma"))
        self._collection = self._client.get_or_create_collection(
            name="docquery_chunks", metadata={"hnsw:space": "cosine"}
        )
        self._embedder = SentenceTransformer(embedding_model)
        self._reranker = CrossEncoder(reranker_model)
        self._bm25_type = BM25Okapi
        self._bm25: Any = None
        self._bm25_ids: list[str] = []
        self._bm25_tokens: list[list[str]] = []
        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        with self._lock:
            records = self._collection.get(include=["documents", "metadatas"])
            self._bm25_ids = records["ids"]
            self._bm25_metadatas = records["metadatas"]
            self._bm25_tokens = [_content_tokens(text or "") for text in records["documents"]]
            self._bm25 = (self._bm25_type(self._bm25_tokens)
                          if self._bm25_tokens and any(self._bm25_tokens) else None)

    def ingest(self, filename: str, data: bytes, chunk_size: int,
               chunk_overlap: int) -> tuple[bool, int]:
        file_hash = hashlib.sha256(data).hexdigest()
        suffix, pages = parse_document(data, filename)
        chunks = [
            chunk
            for page, text in pages
            for chunk in split_text(text, filename, file_hash, chunk_size, chunk_overlap, page)
        ]
        if not chunks:
            raise ValueError("The document contains no text to index.")
        with self._lock:
            existing = self._collection.get(where={"file_hash": file_hash}, include=[])
            if existing["ids"]:
                return False, 0
            ids = [
                hashlib.sha256(
                    f"{file_hash}:{chunk.page}:{chunk.chunk_index}".encode()
                ).hexdigest()
                for chunk in chunks
            ]
            embeddings = self._embedder.encode([chunk.text for chunk in chunks]).tolist()
            self._collection.add(
                ids=ids,
                documents=[chunk.text for chunk in chunks],
                embeddings=embeddings,
                metadatas=[{
                    "filename": chunk.filename,
                    "page": chunk.page or 0,
                    "file_hash": chunk.file_hash,
                    "chunk_index": chunk.chunk_index,
                } for chunk in chunks],
            )
            self._rebuild_bm25()
        return True, len(chunks)

    def search(self, query: str, mode: str = "hybrid", candidate_count: int = 20,
               result_count: int = 5, rerank: bool = True,
               document_id: str | None = None) -> list[RetrievedChunk]:
        with self._lock:
            if self._collection.count() == 0:
                return []
            where = {"file_hash": document_id} if document_id else None
            scoped = self._collection.get(where=where, include=[])
            total = len(scoped["ids"])
            if total == 0:
                return []
            vector_result = self._collection.query(
                query_embeddings=self._embedder.encode([query]).tolist(),
                n_results=min(candidate_count, total),
                include=["documents", "metadatas", "distances"],
                where=where,
            )
            vector_ids = vector_result["ids"][0]
            record_by_id = {
                document_id: RetrievedChunk(
                    id=document_id,
                    text=vector_result["documents"][0][index],
                    filename=vector_result["metadatas"][0][index]["filename"],
                    page=vector_result["metadatas"][0][index].get("page") or None,
                    score=float(vector_result["distances"][0][index]),
                    vector_distance=float(vector_result["distances"][0][index]),
                )
                for index, document_id in enumerate(vector_ids)
            }
            if mode == "vector":
                ranked_ids = vector_ids
            else:
                if self._bm25:
                    scores = self._bm25.get_scores(_content_tokens(query))
                    bm25_ids = [self._bm25_ids[i] for i in
                                sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
                                if scores[i] > 0
                                and (document_id is None
                                     or self._bm25_metadatas[i].get("file_hash") == document_id)
                                ][:candidate_count]
                    missing = [item for item in bm25_ids if item not in record_by_id]
                    if missing:
                        bm25_records = self._collection.get(
                            ids=missing, include=["documents", "metadatas"]
                        )
                        for index, document_id in enumerate(bm25_records["ids"]):
                            meta = bm25_records["metadatas"][index]
                            record_by_id[document_id] = RetrievedChunk(
                                document_id, bm25_records["documents"][index],
                                meta["filename"], meta.get("page") or None,
                            )
                    ranked_ids = [item for item, _ in reciprocal_rank_fusion(vector_ids, bm25_ids)]
                else:
                    ranked_ids = vector_ids
            candidates = [record_by_id[item] for item in ranked_ids[:candidate_count]]
            if rerank and candidates:
                pairs = [(query, candidate.text) for candidate in candidates]
                scores = self._reranker.predict(pairs)
                candidates = [
                    RetrievedChunk(
                        item.id,
                        item.text,
                        item.filename,
                        item.page,
                        float(scores[index]),
                        item.vector_distance,
                    )
                    for index, item in enumerate(candidates)
                ]
                candidates.sort(key=lambda item: item.score, reverse=True)
            return candidates[:result_count]

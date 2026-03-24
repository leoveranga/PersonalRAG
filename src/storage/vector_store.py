from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import chromadb

from src.core.embeddings import OllamaEmbeddingModel
from src.core.ollama_client import OllamaClient
from src.ingestion.chunking import Chunk


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float


@dataclass(frozen=True)
class IndexedDocument:
    document_id: str
    file_name: str
    file_type: str
    ingested_at: str
    chunk_count: int


class PersistentVectorStore:
    def __init__(
        self,
        vectordb_dir: str,
        collection_name: str,
        embedding_dimensions: int,
        ollama_base_url: str,
        ollama_embed_model: str,
        ollama_timeout_seconds: int,
    ) -> None:
        self._ollama_client = OllamaClient(ollama_base_url, ollama_timeout_seconds)
        self._embedding_model = OllamaEmbeddingModel(
            client=self._ollama_client,
            model_name=ollama_embed_model,
            dimensions=embedding_dimensions,
        )
        self._client = chromadb.PersistentClient(path=str(vectordb_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={'hnsw:space': 'cosine'},
        )

    def count(self) -> int:
        return self._collection.count()

    def replace_document(self, document_id: str, chunks: list[Chunk]) -> None:
        if not chunks:
            return

        try:
            self._collection.delete(where={'document_id': document_id})
        except Exception:
            pass

        documents = [chunk.text for chunk in chunks]
        embeddings = self._embedding_model.embed_many(documents)
        metadatas = [_clean_metadata(chunk.metadata) for chunk in chunks]
        ids = [chunk.chunk_id for chunk in chunks]

        self._collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query(self, question: str, top_k: int) -> list[SearchResult]:
        current_count = self.count()
        if current_count == 0:
            return []

        results = self._collection.query(
            query_embeddings=[self._embedding_model.embed(question)],
            n_results=min(top_k, current_count),
            include=['documents', 'metadatas', 'distances'],
        )

        ids = results.get('ids', [[]])[0]
        documents = results.get('documents', [[]])[0]
        metadatas = results.get('metadatas', [[]])[0]
        distances = results.get('distances', [[]])[0]

        matches: list[SearchResult] = []
        for index, chunk_id in enumerate(ids):
            matches.append(
                SearchResult(
                    chunk_id=chunk_id,
                    text=documents[index],
                    metadata=metadatas[index] or {},
                    distance=float(distances[index]) if distances else 0.0,
                )
            )

        return matches

    def list_indexed_documents(self) -> list[IndexedDocument]:
        if self.count() == 0:
            return []

        results = self._collection.get(include=['metadatas'])
        metadatas = results.get('metadatas', [])

        aggregated: dict[str, dict[str, Any]] = {}
        for metadata in metadatas:
            if not metadata:
                continue

            document_id = str(metadata.get('document_id') or '').strip()
            if not document_id:
                continue

            entry = aggregated.setdefault(
                document_id,
                {
                    'file_name': str(metadata.get('file_name') or 'Unknown file'),
                    'file_type': str(metadata.get('file_type') or ''),
                    'ingested_at': str(metadata.get('ingested_at') or ''),
                    'chunk_count': 0,
                },
            )
            entry['chunk_count'] += 1

        documents = [
            IndexedDocument(
                document_id=document_id,
                file_name=entry['file_name'],
                file_type=entry['file_type'],
                ingested_at=entry['ingested_at'],
                chunk_count=int(entry['chunk_count']),
            )
            for document_id, entry in aggregated.items()
        ]
        documents.sort(key=lambda item: (item.file_name.lower(), item.document_id))
        return documents

    def delete_document(self, document_id: str) -> int:
        normalized_document_id = document_id.strip()
        if not normalized_document_id:
            return 0

        chunk_count = self._count_document_chunks(normalized_document_id)
        if chunk_count == 0:
            return 0

        self._collection.delete(where={'document_id': normalized_document_id})
        return chunk_count

    def clear_index(self) -> int:
        results = self._collection.get()
        ids = results.get('ids', [])
        if not ids:
            return 0

        self._collection.delete(ids=ids)
        return len(ids)

    def _count_document_chunks(self, document_id: str) -> int:
        results = self._collection.get(where={'document_id': document_id})
        ids = results.get('ids', [])
        return len(ids)


def _clean_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned

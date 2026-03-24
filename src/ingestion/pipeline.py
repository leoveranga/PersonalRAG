from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.core.config import AppConfig
from src.ingestion.chunking import chunk_sections
from src.ingestion.loaders import load_sections, save_uploaded_file
from src.storage.vector_store import PersistentVectorStore


@dataclass(frozen=True)
class FileIngestionResult:
    file_name: str
    document_id: str | None
    chunks_added: int
    status: str
    message: str


@dataclass(frozen=True)
class IngestionSummary:
    files_processed: int
    successes: int
    failures: int
    chunks_added: int
    results: list[FileIngestionResult]


def ingest_uploaded_files(
    uploaded_files: Sequence[Any],
    config: AppConfig,
    vector_store: PersistentVectorStore,
) -> IngestionSummary:
    results: list[FileIngestionResult] = []
    total_chunks = 0
    successes = 0

    for uploaded_file in uploaded_files:
        file_name = getattr(uploaded_file, 'name', 'upload')
        try:
            saved_upload = save_uploaded_file(config.upload_dir, uploaded_file)
            sections = load_sections(saved_upload)
            chunks = chunk_sections(sections, config.chunk_size, config.chunk_overlap)
            if not chunks:
                raise ValueError('The file did not produce any chunks after parsing.')

            vector_store.replace_document(saved_upload.document_id, chunks)
            chunk_count = len(chunks)
            successes += 1
            total_chunks += chunk_count
            results.append(
                FileIngestionResult(
                    file_name=saved_upload.file_name,
                    document_id=saved_upload.document_id,
                    chunks_added=chunk_count,
                    status='success',
                    message='Document ingested into the persistent vector database.',
                )
            )
        except Exception as exc:
            results.append(
                FileIngestionResult(
                    file_name=file_name,
                    document_id=None,
                    chunks_added=0,
                    status='error',
                    message=str(exc),
                )
            )

    return IngestionSummary(
        files_processed=len(uploaded_files),
        successes=successes,
        failures=len(uploaded_files) - successes,
        chunks_added=total_chunks,
        results=results,
    )

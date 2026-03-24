from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from src.ingestion.loaders import LoadedSection


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]


def chunk_sections(
    sections: Sequence[LoadedSection],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError('chunk_size must be greater than zero.')
    if chunk_overlap < 0:
        raise ValueError('chunk_overlap cannot be negative.')
    if chunk_overlap >= chunk_size:
        raise ValueError('chunk_overlap must be smaller than chunk_size.')

    chunks: list[Chunk] = []
    chunk_index = 0

    for section in sections:
        for part in split_text(section.text, chunk_size, chunk_overlap):
            chunk_id = f"{section.metadata['document_id']}:{chunk_index:05d}"
            metadata = dict(section.metadata)
            metadata['chunk_id'] = chunk_id
            metadata['chunk_index'] = chunk_index
            chunks.append(Chunk(chunk_id=chunk_id, text=part, metadata=metadata))
            chunk_index += 1

    return chunks


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_length = len(cleaned)

    while start < text_length:
        end = min(text_length, start + chunk_size)
        if end < text_length:
            end = _find_boundary(cleaned, start, end, chunk_size)

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = max(start + 1, end - chunk_overlap)
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def _find_boundary(text: str, start: int, end: int, chunk_size: int) -> int:
    window = text[start:end]
    min_boundary = max(1, chunk_size // 2)

    for separator in ('\n\n', '\n', '. ', ' '):
        boundary = window.rfind(separator)
        if boundary >= min_boundary:
            return start + boundary + len(separator)

    return end

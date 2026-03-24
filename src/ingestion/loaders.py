from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.txt', '.md'}
SAFE_NAME_PATTERN = re.compile(r'[^A-Za-z0-9._-]+')


@dataclass(frozen=True)
class SavedUpload:
    document_id: str
    file_hash: str
    file_name: str
    file_type: str
    file_path: Path
    ingested_at: str


@dataclass(frozen=True)
class LoadedSection:
    text: str
    metadata: dict[str, Any]


def save_uploaded_file(upload_dir: Path, uploaded_file: Any) -> SavedUpload:
    upload_dir.mkdir(parents=True, exist_ok=True)

    original_name = Path(getattr(uploaded_file, 'name', 'upload')).name
    file_type = _validate_extension(original_name)
    payload = uploaded_file.getvalue()
    if not payload:
        raise ValueError('The uploaded file is empty.')

    file_hash = hashlib.sha256(payload).hexdigest()
    ingested_at = datetime.now(timezone.utc).isoformat(timespec='seconds')
    safe_name = SAFE_NAME_PATTERN.sub('_', original_name)
    file_path = upload_dir / f'{file_hash[:12]}_{safe_name}'
    file_path.write_bytes(payload)

    return SavedUpload(
        document_id=file_hash,
        file_hash=file_hash,
        file_name=original_name,
        file_type=file_type,
        file_path=file_path,
        ingested_at=ingested_at,
    )


def load_sections(saved_upload: SavedUpload) -> list[LoadedSection]:
    if saved_upload.file_type == '.pdf':
        sections = _load_pdf_sections(saved_upload)
    elif saved_upload.file_type == '.docx':
        sections = _load_docx_sections(saved_upload)
    elif saved_upload.file_type in {'.txt', '.md'}:
        sections = _load_text_sections(saved_upload)
    else:
        raise ValueError(f'Unsupported file type: {saved_upload.file_type}')

    if not sections:
        raise ValueError('No text could be extracted from the uploaded file.')
    return sections


def _load_pdf_sections(saved_upload: SavedUpload) -> list[LoadedSection]:
    reader = PdfReader(str(saved_upload.file_path))
    sections: list[LoadedSection] = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = _normalize_text(page.extract_text() or '')
        if not page_text:
            continue
        metadata = _base_metadata(saved_upload)
        metadata['page_number'] = page_number
        sections.append(LoadedSection(text=page_text, metadata=metadata))
    return sections


def _load_docx_sections(saved_upload: SavedUpload) -> list[LoadedSection]:
    document = DocxDocument(str(saved_upload.file_path))
    text = _normalize_text('\n'.join(paragraph.text for paragraph in document.paragraphs))
    if not text:
        return []
    return [LoadedSection(text=text, metadata=_base_metadata(saved_upload))]


def _load_text_sections(saved_upload: SavedUpload) -> list[LoadedSection]:
    payload = saved_upload.file_path.read_bytes()
    text = _decode_text(payload)
    normalized = _normalize_text(text)
    if not normalized:
        return []
    return [LoadedSection(text=normalized, metadata=_base_metadata(saved_upload))]


def _base_metadata(saved_upload: SavedUpload) -> dict[str, Any]:
    return {
        'document_id': saved_upload.document_id,
        'file_hash': saved_upload.file_hash,
        'file_name': saved_upload.file_name,
        'file_type': saved_upload.file_type,
        'source_path': str(saved_upload.file_path.resolve()),
        'ingested_at': saved_upload.ingested_at,
    }


def _validate_extension(file_name: str) -> str:
    extension = Path(file_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError('Unsupported file type. Only PDF, DOCX, TXT, and MD are allowed.')
    return extension


def _decode_text(payload: bytes) -> str:
    for encoding in ('utf-8', 'utf-8-sig', 'cp1252', 'latin-1'):
        try:
            return payload.decode(encoding)
        except UnicodeDecodeError:
            continue
    return payload.decode('utf-8', errors='ignore')


def _normalize_text(text: str) -> str:
    compact = text.replace('\r\n', '\n').replace('\r', '\n')
    lines = [line.strip() for line in compact.split('\n')]

    normalized_lines: list[str] = []
    previous_blank = False
    for line in lines:
        if not line:
            if not previous_blank:
                normalized_lines.append('')
            previous_blank = True
            continue
        normalized_lines.append(line)
        previous_blank = False

    return '\n'.join(normalized_lines).strip()

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AppConfig:
    base_dir: Path
    upload_dir: Path
    vectordb_dir: Path
    collection_name: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    embedding_dimensions: int
    ollama_base_url: str
    ollama_chat_model: str
    ollama_embed_model: str
    ollama_timeout_seconds: int


def _path_value(base_dir: Path, env_name: str, default: str) -> Path:
    raw_value = os.getenv(env_name, default).strip()
    path = Path(raw_value)
    return path if path.is_absolute() else base_dir / path


def _int_value(env_name: str, default: int, minimum: int = 1) -> int:
    raw_value = os.getenv(env_name)
    if raw_value is None or not raw_value.strip():
        return default

    try:
        parsed = int(raw_value)
    except ValueError:
        return default

    return max(minimum, parsed)


def normalize_ollama_base_url(raw_value: str) -> str:
    value = raw_value.strip().rstrip('/')
    if not value:
        value = 'http://localhost:11434'
    if value.endswith('/api'):
        return value
    return f'{value}/api'


def create_config(
    *,
    base_dir: Path,
    upload_dir: str | Path,
    vectordb_dir: str | Path,
    collection_name: str,
    chunk_size: int,
    chunk_overlap: int,
    top_k: int,
    embedding_dimensions: int,
    ollama_base_url: str,
    ollama_chat_model: str,
    ollama_embed_model: str,
    ollama_timeout_seconds: int,
) -> AppConfig:
    resolved_upload_dir = resolve_config_path(base_dir, upload_dir)
    resolved_vectordb_dir = resolve_config_path(base_dir, vectordb_dir)

    safe_chunk_size = max(100, int(chunk_size))
    safe_chunk_overlap = max(0, int(chunk_overlap))
    if safe_chunk_overlap >= safe_chunk_size:
        safe_chunk_overlap = max(0, safe_chunk_size // 5)

    config = AppConfig(
        base_dir=base_dir,
        upload_dir=resolved_upload_dir,
        vectordb_dir=resolved_vectordb_dir,
        collection_name=collection_name.strip() or 'rag_documents',
        chunk_size=safe_chunk_size,
        chunk_overlap=safe_chunk_overlap,
        top_k=max(1, int(top_k)),
        embedding_dimensions=max(64, int(embedding_dimensions)),
        ollama_base_url=normalize_ollama_base_url(ollama_base_url),
        ollama_chat_model=ollama_chat_model.strip() or 'gemma3:1b',
        ollama_embed_model=ollama_embed_model.strip() or 'nomic-embed-text',
        ollama_timeout_seconds=max(10, int(ollama_timeout_seconds)),
    )

    config.upload_dir.mkdir(parents=True, exist_ok=True)
    config.vectordb_dir.mkdir(parents=True, exist_ok=True)
    return config


def resolve_config_path(base_dir: Path, raw_path: str | Path) -> Path:
    path = Path(str(raw_path).strip())
    if not str(path):
        path = base_dir
    return path if path.is_absolute() else base_dir / path


def display_config_path(base_dir: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(base_dir.resolve()))
    except ValueError:
        return str(path)


def load_config() -> AppConfig:
    return create_config(
        base_dir=BASE_DIR,
        upload_dir=_path_value(BASE_DIR, 'UPLOAD_DIR', 'data/uploads'),
        vectordb_dir=_path_value(BASE_DIR, 'VECTORDB_DIR', 'data/vectordb'),
        collection_name=os.getenv('COLLECTION_NAME', 'rag_documents').strip() or 'rag_documents',
        chunk_size=_int_value('CHUNK_SIZE', 800, minimum=100),
        chunk_overlap=_int_value('CHUNK_OVERLAP', 100, minimum=0),
        top_k=_int_value('TOP_K', 4, minimum=1),
        embedding_dimensions=_int_value('EMBEDDING_DIMENSIONS', 384, minimum=64),
        ollama_base_url=os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434'),
        ollama_chat_model=os.getenv('OLLAMA_CHAT_MODEL', 'gemma3:1b'),
        ollama_embed_model=os.getenv('OLLAMA_EMBED_MODEL', 'nomic-embed-text'),
        ollama_timeout_seconds=_int_value('OLLAMA_TIMEOUT_SECONDS', 120, minimum=10),
    )

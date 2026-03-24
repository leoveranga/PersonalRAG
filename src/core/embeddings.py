from __future__ import annotations

from typing import Iterable

from src.core.ollama_client import OllamaClient


class OllamaEmbeddingModel:
    def __init__(self, client: OllamaClient, model_name: str, dimensions: int) -> None:
        self.client = client
        self.model_name = model_name
        self.dimensions = max(64, dimensions)

    def embed(self, text: str) -> list[float]:
        embeddings = self.client.embed(self.model_name, [text], self.dimensions)
        return embeddings[0]

    def embed_many(self, texts: Iterable[str]) -> list[list[float]]:
        text_list = list(texts)
        if not text_list:
            return []
        return self.client.embed(self.model_name, text_list, self.dimensions)

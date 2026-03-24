from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import requests


class OllamaClientError(RuntimeError):
    pass


@dataclass(frozen=True)
class OllamaModelInfo:
    name: str
    model: str
    size: int | None
    modified_at: str | None


class OllamaClient:
    def __init__(self, base_url: str, timeout_seconds: int = 120) -> None:
        self.base_url = base_url.rstrip('/')
        self.timeout_seconds = max(10, timeout_seconds)

    def list_models(self) -> list[OllamaModelInfo]:
        payload = self._request_json('GET', '/tags')
        models = payload.get('models', [])
        if not isinstance(models, list):
            raise OllamaClientError('Ollama returned an invalid model list.')

        return [
            OllamaModelInfo(
                name=str(model.get('name') or model.get('model') or ''),
                model=str(model.get('model') or model.get('name') or ''),
                size=int(model['size']) if isinstance(model.get('size'), int) else None,
                modified_at=str(model.get('modified_at')) if model.get('modified_at') else None,
            )
            for model in models
            if model.get('name') or model.get('model')
        ]

    def embed(self, model: str, texts: Sequence[str], dimensions: int | None = None) -> list[list[float]]:
        if not texts:
            return []

        body: dict[str, Any] = {
            'model': model,
            'input': list(texts),
            'truncate': True,
        }
        if dimensions is not None:
            body['dimensions'] = dimensions

        try:
            payload = self._request_json('POST', '/embed', json_body=body)
            embeddings = payload.get('embeddings')
            if not isinstance(embeddings, list) or not embeddings:
                raise OllamaClientError('Ollama did not return embeddings.')
            return [[float(value) for value in embedding] for embedding in embeddings]
        except OllamaClientError as exc:
            if not self._should_try_legacy_embeddings(exc):
                raise

        # Compatibility fallback for older Ollama versions that expose /api/embeddings.
        legacy_embeddings: list[list[float]] = []
        for text in texts:
            legacy_payload = self._request_json(
                'POST',
                '/embeddings',
                json_body={
                    'model': model,
                    'prompt': text,
                },
            )
            embedding = legacy_payload.get('embedding')
            if not isinstance(embedding, list) or not embedding:
                raise OllamaClientError('Ollama legacy embeddings endpoint returned no embedding vector.')
            legacy_embeddings.append([float(value) for value in embedding])

        return legacy_embeddings

    def chat(self, model: str, messages: Sequence[dict[str, Any]]) -> str:
        payload = self._request_json(
            'POST',
            '/chat',
            json_body={
                'model': model,
                'messages': list(messages),
                'stream': False,
                'options': {
                    'temperature': 0.2,
                },
            },
        )
        message = payload.get('message') or {}
        content = str(message.get('content') or '').strip()
        if not content:
            raise OllamaClientError('Ollama returned an empty chat response.')
        return content

    def _request_json(self, method: str, path: str, json_body: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f'{self.base_url}{path}'
        try:
            response = requests.request(method, url, json=json_body, timeout=self.timeout_seconds)
        except requests.RequestException as exc:
            raise OllamaClientError(
                f'Could not reach Ollama at {self.base_url}. Make sure Ollama is running and reachable. Details: {exc}'
            ) from exc

        if response.status_code >= 400:
            detail = self._error_detail(response)
            raise OllamaClientError(
                f'Ollama request to {path} failed with status {response.status_code}. Details: {detail}'
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaClientError('Ollama returned a non-JSON response.') from exc

        if isinstance(payload, dict) and payload.get('error'):
            raise OllamaClientError(str(payload['error']))
        if not isinstance(payload, dict):
            raise OllamaClientError('Ollama returned an unexpected response payload.')
        return payload

    def _error_detail(self, response: requests.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return response.text.strip() or response.reason

        if isinstance(payload, dict) and payload.get('error'):
            return str(payload['error'])
        return str(payload)

    def _should_try_legacy_embeddings(self, exc: OllamaClientError) -> bool:
        message = str(exc)
        return '/embed' in message and ('status 404' in message or 'status 405' in message or 'status 501' in message)

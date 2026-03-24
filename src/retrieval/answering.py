from __future__ import annotations

from dataclasses import dataclass

from src.core.ollama_client import OllamaClient, OllamaClientError
from src.storage.vector_store import PersistentVectorStore, SearchResult


SYSTEM_PROMPT = """You are a careful retrieval-augmented assistant.
Answer only from the supplied context.
If the context does not contain the answer, say you do not know based on the indexed documents.
When you use information from the context, cite the relevant sources inline like [1] or [2].
Do not invent facts that are not grounded in the retrieved context."""


@dataclass(frozen=True)
class AnswerBundle:
    answer: str
    matches: list[SearchResult]
    error_message: str | None = None


def answer_question(
    question: str,
    vector_store: PersistentVectorStore,
    top_k: int,
    ollama_base_url: str,
    ollama_chat_model: str,
    ollama_timeout_seconds: int,
) -> AnswerBundle:
    normalized_question = question.strip()
    if not normalized_question:
        return AnswerBundle(answer='Enter a question to query the indexed documents.', matches=[])

    matches = vector_store.query(normalized_question, top_k)
    if not matches:
        return AnswerBundle(
            answer='No relevant chunks were found. Upload documents first or try a more specific question.',
            matches=[],
        )

    client = OllamaClient(ollama_base_url, ollama_timeout_seconds)
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': _build_user_prompt(normalized_question, matches)},
    ]

    try:
        answer = client.chat(ollama_chat_model, messages)
    except OllamaClientError as exc:
        return AnswerBundle(
            answer='Ollama could not generate an answer.',
            matches=matches,
            error_message=str(exc),
        )

    return AnswerBundle(answer=answer, matches=matches)


def _build_user_prompt(question: str, matches: list[SearchResult]) -> str:
    context_parts: list[str] = []
    for index, match in enumerate(matches, start=1):
        file_name = match.metadata.get('file_name', 'Unknown file')
        page_number = match.metadata.get('page_number')
        source_label = f'Source {index}: {file_name}'
        if page_number:
            source_label += f', page {page_number}'
        context_parts.append(f'[{index}] {source_label}\n{match.text}')

    context = '\n\n'.join(context_parts)
    return (
        'Use the retrieved context below to answer the question. '\
        'If the answer is incomplete or missing from the context, say so clearly.\n\n'
        f'Question:\n{question}\n\n'
        f'Context:\n{context}'
    )

# Agent

## Role

The agent is responsible for implementing and maintaining a Streamlit-based RAG system with persistent document ingestion and retrieval.

## Primary Objectives

- Build a usable Streamlit interface
- Support ingestion of `pdf`, `docx`, `txt`, and `md`
- Persist embeddings and metadata in a vector database
- Enable grounded question answering over ingested content
- Keep the codebase modular and easy to extend

## Working Assumptions

- Python is the implementation language
- The app runs locally during initial development
- Persistent storage is file-system based by default
- `Chroma` is the default vector database unless replaced later
- Embedding and chat model providers may change over time

## Responsibilities

### Architecture

- Maintain clear boundaries between UI, ingestion, retrieval, and storage
- Avoid tight coupling between model provider code and app logic
- Keep configuration centralized

### Ingestion Pipeline

- Validate supported file types
- Extract text safely from each format
- Preserve document and chunk metadata
- Handle empty or invalid files gracefully
- Persist processed chunks to the vector database

### Retrieval Pipeline

- Embed the user query
- Retrieve the most relevant chunks
- Build a context package for answer generation
- Return answers with source traceability

### Streamlit UX

- Keep the interface simple and responsive
- Show clear ingestion progress and failure states
- Expose enough controls for testing without overloading the UI

## Constraints

- Do not assume uploaded content is clean or consistently encoded
- Do not keep vector data in memory only
- Do not discard source metadata that may be needed for citations
- Do not hard-code provider secrets

## Definition of Done

A change is complete when:

1. The app behavior is implemented end-to-end
2. Persistent vector storage works across restarts
3. Supported file types ingest correctly
4. Retrieval returns relevant chunks with metadata
5. The Streamlit UI exposes the feature clearly

## Default Deliverables

- Streamlit app entry point
- Config module or environment template
- Ingestion service
- Retrieval service
- Vector store integration
- Minimal usage instructions

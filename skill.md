# Skill

## Purpose

This project skill defines the baseline engineering expectations for building and extending the Streamlit RAG application.

## Default Skill Scope

The app should support:

- Uploading `pdf`, `docx`, `txt`, and `md` files
- Text extraction and normalization
- Chunking documents into retrieval-ready segments
- Embedding text with a configurable model
- Persisting vectors and metadata in a local vector database
- Retrieving relevant chunks for question answering
- Displaying answers and sources in Streamlit

## Development Rules

- Prefer small, testable modules over a single large `app.py`
- Keep ingestion, retrieval, and UI logic separated
- Store configuration in environment variables or a dedicated config module
- Preserve document metadata throughout the pipeline
- Make the vector store path configurable, but default to a local persistent directory
- Design for provider swapability for embeddings and LLMs

## Default Components

### Ingestion

- File validation
- File-type specific loaders
- Text cleaning
- Chunking
- Metadata enrichment
- Upsert into vector store

### Retrieval

- Query embedding
- Similarity search
- Context assembly
- Prompt construction
- Answer generation

### UI

- File uploader
- Ingestion status panel
- Question input
- Retrieved source display
- Configuration sidebar

## Quality Bar

- Clear error messages for unsupported or failed file ingestion
- No silent data loss during parsing or chunking
- Persistent storage must survive app restart
- Retrieval results should include enough metadata for traceability
- Defaults should work locally with minimal setup

## Suggested Defaults

- Chunk size: `800`
- Chunk overlap: `100`
- Top-k retrieval: `4`
- Vector DB directory: `data/vectordb`
- Upload staging directory: `data/uploads`

## Future Extensions

- Duplicate detection by file hash
- Collection management
- Multi-user sessions
- OCR support for scanned PDFs
- Hybrid retrieval
- Conversation memory
- Evaluation workflow for retrieval quality

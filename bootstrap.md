# Bootstrap

## Project

Build a Streamlit application with Retrieval-Augmented Generation (RAG).

The existing project markdown files such as `bootstrap.md`, `skill.md`, and `agent.md` should also be ingestible as standard `.md` documents.

The app must:

- Accept `pdf`, `docx`, `txt`, and `md` uploads
- Extract and normalize document text
- Chunk and embed content
- Store embeddings in a persistent vector database
- Retrieve relevant chunks for question answering
- Support repeat app runs without losing the index

## Default Technical Direction

- UI: Streamlit
- Language: Python 3.11+
- Document parsing:
  - PDF: `pypdf`
  - DOCX: `python-docx`
  - TXT and MD: built-in file decoding with UTF-8 fallback handling
- Chunking: recursive text splitter with overlap
- Embeddings: provider configurable
- Vector database: `Chroma` with persistent local storage by default
- LLM: provider configurable
- Config: `.env` + `config.py`

## Initial Folder Plan

```text
RAG/
  app.py
  requirements.txt
  .env.example
  bootstrap.md
  skill.md
  agent.md
  src/
    ingestion/
    retrieval/
    ui/
    core/
    storage/
  data/
    uploads/
    vectordb/
```

## Core User Flows

### 1. Ingest Documents

User uploads one or more files. The app validates file type, extracts text, chunks content, creates embeddings, and writes vectors plus metadata to persistent storage.

### 2. Ask Questions

User submits a question. The app embeds the query, retrieves top relevant chunks, constructs a prompt with context, and returns an answer with source references.

### 3. Reuse Existing Index

On restart, the app reconnects to the existing vector database and can answer questions without re-uploading previous files.

## Default Metadata

Each chunk should store:

- `document_id`
- `file_name`
- `file_type`
- `chunk_id`
- `page_number` when available
- `source_path` when applicable
- `ingested_at`

## Non-Functional Defaults

- Keep the system local-first
- Persist vector data on disk
- Avoid duplicate ingestion when possible
- Show ingestion status and errors in the UI
- Keep code modular so embedding model and vector DB can be swapped later

## First Implementation Tasks

1. Create base Streamlit app shell
2. Add multi-file uploader for `pdf`, `docx`, `txt`, `md`
3. Implement text extraction by file type
4. Implement chunking and metadata generation
5. Add persistent vector store integration
6. Add retrieval + answer generation flow
7. Show retrieved sources in the UI
8. Add basic logging and error handling

## Acceptance Criteria

- Uploaded `pdf`, `docx`, `txt`, and `md` files can be ingested successfully
- Vector index persists between app restarts
- User can ask questions against ingested documents
- App returns answers grounded in retrieved chunks
- Sources are visible to the user

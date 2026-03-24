# Personal RAG

A local-first Streamlit application for Retrieval-Augmented Generation (RAG) using Ollama and a persistent Chroma vector database.

The app lets you upload documents, generate embeddings with a local Ollama embedding model, persist those embeddings to disk, retrieve relevant chunks for a question, and generate a grounded answer using a local Ollama chat model.

## Features

- Streamlit UI for local document ingestion and question answering
- Persistent Chroma vector database stored on disk
- Ollama-backed embeddings and Ollama-backed answer generation
- Supports `pdf`, `docx`, `txt`, and `md` files
- Markdown files are ingested as plain text, including project docs such as `bootstrap.md`, `skill.md`, and `agent.md`
- Configurable upload folder, vector DB folder, chunk size, chunk overlap, top-k retrieval, and embedding dimensions
- Configurable Ollama base URL, chat model, embedding model, and timeout
- Index management UI for removing one indexed document or clearing the full vector index
- Survives app restarts because uploaded files and vectors are stored locally

## How It Works

1. You upload one or more files in the `Ingest Documents` tab.
2. The app saves each file under `data/uploads` or your configured upload folder.
3. Text is extracted based on file type.
4. Extracted text is chunked with overlap.
5. Chunks are embedded through Ollama.
6. Embeddings and metadata are stored in Chroma under a persistent local collection.
7. In the `Ask Questions` tab, your query is embedded through Ollama.
8. Chroma retrieves the nearest chunks.
9. The retrieved context is passed to an Ollama chat model to generate a grounded answer.
10. The UI shows the answer and the retrieved source chunks.

## Supported File Types

- `pdf`
- `docx`
- `txt`
- `md`

Notes:
- `pdf` extraction uses `pypdf`
- `docx` extraction uses `python-docx`
- `txt` and `md` files use built-in text decoding with UTF-8 fallback handling
- Scanned PDFs without embedded text are not OCR'd by this project

## Project Structure

```text
RAG/
  app.py
  README.md
  requirements.txt
  .env.example
  bootstrap.md
  skill.md
  agent.md
  data/
    uploads/
    vectordb/
  src/
    core/
      config.py
      embeddings.py
      ollama_client.py
    ingestion/
      loaders.py
      chunking.py
      pipeline.py
    retrieval/
      answering.py
    storage/
      vector_store.py
```

## Requirements

- Python 3.11 or newer
- Ollama installed locally
- A local Ollama chat model pulled
- A local Ollama embedding model pulled

The app currently defaults to:

- Chat model: `gemma3:1b`
- Embedding model: `nomic-embed-text`

## Ollama Setup

Install and run Ollama on your machine.

Pull a chat model:

```powershell
ollama pull gemma3:1b
```

Pull an embedding model:

```powershell
ollama pull nomic-embed-text
```

Check what is installed:

```powershell
ollama list
```

The app expects Ollama to be reachable at `http://localhost:11434` by default.

## Installation

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Optionally copy `.env.example` to `.env` and adjust values.

## Run the App

```powershell
streamlit run app.py
```

## Configuration

Configuration comes from `.env` defaults plus runtime values in the Streamlit sidebar.

### Environment Variables

| Name | Default | Description |
| --- | --- | --- |
| `COLLECTION_NAME` | `rag_documents` | Chroma collection name |
| `UPLOAD_DIR` | `data/uploads` | Folder used to store uploaded files |
| `VECTORDB_DIR` | `data/vectordb` | Folder used for persistent Chroma storage |
| `CHUNK_SIZE` | `800` | Maximum chunk length |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `TOP_K` | `4` | Number of retrieved chunks used during answering |
| `EMBEDDING_DIMENSIONS` | `384` | Requested embedding dimension size |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama host; the app normalizes this to `/api` internally |
| `OLLAMA_CHAT_MODEL` | `gemma3:1b` | Ollama model used for answer generation |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Ollama model used for embeddings |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Timeout for Ollama HTTP requests |

### Runtime Sidebar Settings

The sidebar lets you change values without editing `.env`:

- Uploads Folder
- Vector DB Folder
- Chunk Size
- Chunk Overlap
- Top K
- Embedding Dimensions
- Ollama Base URL
- Chat Model
- Embedding Model
- Timeout Seconds

Use `Apply Settings` to switch the active runtime configuration and `Reset Defaults` to restore `.env` values.

Note:
- Sidebar changes affect the current app session
- The app does not currently persist sidebar edits back into `.env`

## Using the App

### 1. Ingest Documents

Open the `Ingest Documents` tab and upload one or more supported files.

The app will:

- validate the file type
- save the uploaded file locally
- extract text
- chunk the text
- call Ollama for embeddings
- write embeddings and metadata into Chroma

After ingestion, the app shows:

- files processed
- chunks added
- failures, if any

### 2. Ask Questions

Open the `Ask Questions` tab and enter a question about the indexed documents.

The app will:

- embed the question through Ollama
- retrieve top matching chunks from Chroma
- build a prompt from retrieved context
- call the configured Ollama chat model
- show the answer and source chunks

### 3. Manage Indexed Chunks

In the `Ingest Documents` tab, the `Manage Indexed Chunks` section lets you:

- remove all chunks associated with a selected indexed document
- clear the entire vector index

This affects the persistent Chroma collection, not just the current session.

## Stored Metadata

Each chunk keeps metadata for traceability:

- `document_id`
- `file_hash`
- `file_name`
- `file_type`
- `chunk_id`
- `chunk_index`
- `page_number` for PDFs when available
- `source_path`
- `ingested_at`

## Current Technical Notes

- Embeddings are generated through Ollama, not OpenAI or a remote API
- Answers are generated through Ollama chat, not through a cloud LLM provider
- The app includes compatibility logic for older Ollama servers that expose `/api/embeddings` instead of `/api/embed`
- Chroma storage is persistent on disk, so indexed chunks remain available across app restarts
- The app clears stale cached vector-store instances if the underlying class changes between runs

## Troubleshooting

### Error: embedding model not found

Example:

```text
Ollama request to /embeddings failed with status 404. Details: model "nomic-embed-text" not found, try pulling it first
```

Fix:

```powershell
ollama pull nomic-embed-text
```

### Error: this model does not support embeddings

Your configured embedding model is a chat model rather than an embedding model.

Fix:
- switch `Embedding Model` in the sidebar to an embedding-capable model
- or pull `nomic-embed-text`

### Ollama is reachable but ingestion still fails

Check both:

- the configured chat model exists locally
- the configured embedding model exists locally and supports embeddings

Useful command:

```powershell
ollama list
```

### No indexed documents appear

Possible reasons:

- ingestion failed before embeddings were written
- the app is pointed at a different `Vector DB Folder`
- the index was cleared with `Clear All Indexed Chunks`

### PDFs ingest poorly

`pypdf` only extracts embedded text. Image-based or scanned PDFs need OCR, which is not implemented yet.

## Development Notes

The app was built around three project docs:

- [bootstrap.md](./bootstrap.md)
- [skill.md](./skill.md)
- [agent.md](./agent.md)

These documents define the original scope, engineering rules, and agent responsibilities for the project. Since `.md` is now supported, these files can also be ingested into the app as content sources.

## Known Limitations

- No OCR for scanned PDFs
- No authentication or multi-user separation
- Sidebar configuration is not persisted back to `.env`
- No evaluation framework for retrieval quality yet
- No conversation memory beyond the current single question/answer flow

## Next Possible Improvements

- Save sidebar settings back to `.env`
- Add OCR support for scanned PDFs
- Add collection management and multiple indexes
- Add chunk-level delete controls in addition to document-level delete
- Add citation formatting with richer source metadata
- Add tests for loaders, chunking, and vector-store operations
- Add Docker support for local deployment

## License

Add a project license if this repository will be shared or published.

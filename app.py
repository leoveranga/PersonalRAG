from __future__ import annotations

import streamlit as st

from src.core.config import AppConfig, create_config, display_config_path, load_config
from src.core.ollama_client import OllamaClient, OllamaClientError
from src.ingestion.pipeline import IngestionSummary, ingest_uploaded_files
from src.retrieval.answering import AnswerBundle, answer_question
from src.storage.vector_store import IndexedDocument, PersistentVectorStore


st.set_page_config(
    page_title='Local Streamlit RAG',
    page_icon=':books:',
    layout='wide',
)

SETTINGS_KEYS = {
    'upload_dir': 'settings_upload_dir',
    'vectordb_dir': 'settings_vectordb_dir',
    'chunk_size': 'settings_chunk_size',
    'chunk_overlap': 'settings_chunk_overlap',
    'top_k': 'settings_top_k',
    'embedding_dimensions': 'settings_embedding_dimensions',
    'ollama_base_url': 'settings_ollama_base_url',
    'ollama_chat_model': 'settings_ollama_chat_model',
    'ollama_embed_model': 'settings_ollama_embed_model',
    'ollama_timeout_seconds': 'settings_ollama_timeout_seconds',
}


@st.cache_resource
def get_vector_store(config: AppConfig) -> PersistentVectorStore:
    return PersistentVectorStore(
        vectordb_dir=str(config.vectordb_dir),
        collection_name=config.collection_name,
        embedding_dimensions=config.embedding_dimensions,
        ollama_base_url=config.ollama_base_url,
        ollama_embed_model=config.ollama_embed_model,
        ollama_timeout_seconds=config.ollama_timeout_seconds,
    )


def get_fresh_vector_store(config: AppConfig) -> PersistentVectorStore:
    vector_store = get_vector_store(config)
    required_methods = ('list_indexed_documents', 'delete_document', 'clear_index')
    if all(hasattr(vector_store, method_name) for method_name in required_methods):
        return vector_store

    get_vector_store.clear()
    return get_vector_store(config)


@st.cache_data(ttl=10, show_spinner=False)
def get_available_ollama_models(base_url: str, timeout_seconds: int) -> tuple[list[str], str | None]:
    client = OllamaClient(base_url, timeout_seconds)
    try:
        models = client.list_models()
    except OllamaClientError as exc:
        return [], str(exc)
    return [model.name for model in models], None


def initialize_settings(default_config: AppConfig) -> None:
    defaults = {
        SETTINGS_KEYS['upload_dir']: display_config_path(default_config.base_dir, default_config.upload_dir),
        SETTINGS_KEYS['vectordb_dir']: display_config_path(default_config.base_dir, default_config.vectordb_dir),
        SETTINGS_KEYS['chunk_size']: default_config.chunk_size,
        SETTINGS_KEYS['chunk_overlap']: default_config.chunk_overlap,
        SETTINGS_KEYS['top_k']: default_config.top_k,
        SETTINGS_KEYS['embedding_dimensions']: default_config.embedding_dimensions,
        SETTINGS_KEYS['ollama_base_url']: default_config.ollama_base_url,
        SETTINGS_KEYS['ollama_chat_model']: default_config.ollama_chat_model,
        SETTINGS_KEYS['ollama_embed_model']: default_config.ollama_embed_model,
        SETTINGS_KEYS['ollama_timeout_seconds']: default_config.ollama_timeout_seconds,
    }

    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def get_active_config(default_config: AppConfig) -> AppConfig:
    return create_config(
        base_dir=default_config.base_dir,
        upload_dir=st.session_state[SETTINGS_KEYS['upload_dir']],
        vectordb_dir=st.session_state[SETTINGS_KEYS['vectordb_dir']],
        collection_name=default_config.collection_name,
        chunk_size=int(st.session_state[SETTINGS_KEYS['chunk_size']]),
        chunk_overlap=int(st.session_state[SETTINGS_KEYS['chunk_overlap']]),
        top_k=int(st.session_state[SETTINGS_KEYS['top_k']]),
        embedding_dimensions=int(st.session_state[SETTINGS_KEYS['embedding_dimensions']]),
        ollama_base_url=str(st.session_state[SETTINGS_KEYS['ollama_base_url']]),
        ollama_chat_model=str(st.session_state[SETTINGS_KEYS['ollama_chat_model']]),
        ollama_embed_model=str(st.session_state[SETTINGS_KEYS['ollama_embed_model']]),
        ollama_timeout_seconds=int(st.session_state[SETTINGS_KEYS['ollama_timeout_seconds']]),
    )


def reset_settings(default_config: AppConfig) -> None:
    st.session_state[SETTINGS_KEYS['upload_dir']] = display_config_path(default_config.base_dir, default_config.upload_dir)
    st.session_state[SETTINGS_KEYS['vectordb_dir']] = display_config_path(default_config.base_dir, default_config.vectordb_dir)
    st.session_state[SETTINGS_KEYS['chunk_size']] = default_config.chunk_size
    st.session_state[SETTINGS_KEYS['chunk_overlap']] = default_config.chunk_overlap
    st.session_state[SETTINGS_KEYS['top_k']] = default_config.top_k
    st.session_state[SETTINGS_KEYS['embedding_dimensions']] = default_config.embedding_dimensions
    st.session_state[SETTINGS_KEYS['ollama_base_url']] = default_config.ollama_base_url
    st.session_state[SETTINGS_KEYS['ollama_chat_model']] = default_config.ollama_chat_model
    st.session_state[SETTINGS_KEYS['ollama_embed_model']] = default_config.ollama_embed_model
    st.session_state[SETTINGS_KEYS['ollama_timeout_seconds']] = default_config.ollama_timeout_seconds
    st.session_state.pop('last_ingestion_summary', None)
    st.session_state.pop('last_answer_bundle', None)


def render_sidebar(default_config: AppConfig, config: AppConfig, vector_store: PersistentVectorStore | None) -> None:
    st.sidebar.title('Workspace')
    st.sidebar.caption('Local-first RAG app with persistent Chroma storage and Ollama generation.')

    if vector_store is None:
        st.sidebar.metric('Indexed Chunks', 'Error')
    else:
        st.sidebar.metric('Indexed Chunks', vector_store.count())

    available_models, connection_error = get_available_ollama_models(
        config.ollama_base_url,
        config.ollama_timeout_seconds,
    )

    with st.sidebar.form('settings-form'):
        st.write('### Storage & Retrieval')
        upload_dir = st.text_input('Uploads Folder', key=SETTINGS_KEYS['upload_dir'])
        vectordb_dir = st.text_input('Vector DB Folder', key=SETTINGS_KEYS['vectordb_dir'])
        chunk_size = st.number_input('Chunk Size', min_value=100, step=50, key=SETTINGS_KEYS['chunk_size'])
        chunk_overlap = st.number_input('Chunk Overlap', min_value=0, step=25, key=SETTINGS_KEYS['chunk_overlap'])
        top_k = st.number_input('Top K', min_value=1, step=1, key=SETTINGS_KEYS['top_k'])
        embedding_dimensions = st.number_input(
            'Embedding Dimensions',
            min_value=64,
            step=32,
            key=SETTINGS_KEYS['embedding_dimensions'],
        )

        st.write('### Ollama')
        ollama_base_url = st.text_input('Ollama Base URL', key=SETTINGS_KEYS['ollama_base_url'])
        ollama_chat_model = st.text_input('Chat Model', key=SETTINGS_KEYS['ollama_chat_model'])
        ollama_embed_model = st.text_input('Embedding Model', key=SETTINGS_KEYS['ollama_embed_model'])
        ollama_timeout_seconds = st.number_input(
            'Timeout Seconds',
            min_value=10,
            step=10,
            key=SETTINGS_KEYS['ollama_timeout_seconds'],
        )

        apply_clicked = st.form_submit_button('Apply Settings', use_container_width=True)
        reset_clicked = st.form_submit_button('Reset Defaults', use_container_width=True)

    if apply_clicked:
        if int(chunk_overlap) >= int(chunk_size):
            st.sidebar.error('Chunk Overlap must be smaller than Chunk Size.')
        elif not str(upload_dir).strip() or not str(vectordb_dir).strip():
            st.sidebar.error('Uploads Folder and Vector DB Folder cannot be empty.')
        elif not str(ollama_base_url).strip() or not str(ollama_chat_model).strip() or not str(ollama_embed_model).strip():
            st.sidebar.error('Ollama Base URL, Chat Model, and Embedding Model cannot be empty.')
        else:
            st.session_state.pop('last_ingestion_summary', None)
            st.session_state.pop('last_answer_bundle', None)
            st.rerun()

    if reset_clicked:
        reset_settings(default_config)
        st.rerun()

    st.sidebar.write('### Ollama Status')
    if connection_error:
        st.sidebar.error(connection_error)
    else:
        st.sidebar.success('Connected to Ollama.')
        if available_models:
            st.sidebar.caption('Installed models: ' + ', '.join(available_models))
            if config.ollama_chat_model not in available_models:
                st.sidebar.warning(f"Configured chat model `{config.ollama_chat_model}` is not currently installed. Choose one of the installed models shown below.")
            if config.ollama_embed_model not in available_models:
                st.sidebar.warning(f"Configured embedding model `{config.ollama_embed_model}` is not currently installed. Pull `nomic-embed-text` with `ollama pull nomic-embed-text` or choose another embedding-capable model.")
        else:
            st.sidebar.warning('Ollama is reachable, but no local models were reported by `/api/tags`.')

    st.sidebar.write('### Active Values')
    st.sidebar.write(f'Uploads: `{config.upload_dir}`')
    st.sidebar.write(f'Vector DB: `{config.vectordb_dir}`')
    st.sidebar.write(f'Chunk Size: `{config.chunk_size}`')
    st.sidebar.write(f'Chunk Overlap: `{config.chunk_overlap}`')
    st.sidebar.write(f'Top K: `{config.top_k}`')
    st.sidebar.write(f'Embedding Dimensions: `{config.embedding_dimensions}`')
    st.sidebar.write(f'Ollama Base URL: `{config.ollama_base_url}`')
    st.sidebar.write(f'Chat Model: `{config.ollama_chat_model}`')
    st.sidebar.write(f'Embedding Model: `{config.ollama_embed_model}`')
    st.sidebar.write(f'Timeout Seconds: `{config.ollama_timeout_seconds}`')


def render_ingestion(summary: IngestionSummary | None) -> None:
    if summary is None:
        return

    st.write('### Ingestion Results')
    st.write(
        f"Processed `{summary.files_processed}` file(s), added `{summary.chunks_added}` chunk(s), "
        f"with `{summary.failures}` failure(s)."
    )

    for result in summary.results:
        if result.status == 'success':
            st.success(f"{result.file_name}: {result.message} ({result.chunks_added} chunks)")
        else:
            st.error(f"{result.file_name}: {result.message}")


def render_index_manager(vector_store: PersistentVectorStore) -> None:
    st.write('### Manage Indexed Chunks')

    action_message = st.session_state.pop('index_action_message', None)
    if action_message:
        st.success(action_message)

    documents = vector_store.list_indexed_documents()
    total_chunks = sum(document.chunk_count for document in documents)

    if not documents:
        st.caption('No indexed documents are currently stored in the vector database.')
        return

    st.caption(f'Indexed documents: `{len(documents)}` | Indexed chunks: `{total_chunks}`')

    options = {format_document_option(document): document for document in documents}
    selected_label = st.selectbox(
        'Indexed documents',
        options=list(options.keys()),
        key='indexed_document_selection',
    )
    selected_document = options[selected_label]

    remove_column, clear_column = st.columns(2)
    with remove_column:
        remove_clicked = st.button('Remove Selected Document', type='secondary', use_container_width=True)
    with clear_column:
        clear_clicked = st.button('Clear All Indexed Chunks', type='secondary', use_container_width=True)

    if remove_clicked:
        removed_chunks = vector_store.delete_document(selected_document.document_id)
        st.session_state.pop('last_answer_bundle', None)
        st.session_state['index_action_message'] = (
            f"Removed `{removed_chunks}` chunk(s) for `{selected_document.file_name}`."
            if removed_chunks
            else f"No chunks were removed for `{selected_document.file_name}`."
        )
        st.rerun()

    if clear_clicked:
        removed_chunks = vector_store.clear_index()
        st.session_state.pop('last_answer_bundle', None)
        st.session_state['index_action_message'] = (
            f"Removed all indexed chunks: `{removed_chunks}` chunk(s) deleted."
            if removed_chunks
            else 'The vector database was already empty.'
        )
        st.rerun()


def format_document_option(document: IndexedDocument) -> str:
    extension = document.file_type or 'unknown'
    return f'{document.file_name} | {document.chunk_count} chunks | {extension}'


def render_answer(bundle: AnswerBundle | None) -> None:
    if bundle is None:
        return

    st.write('### Answer')
    if bundle.error_message:
        st.error(bundle.error_message)
        st.warning(bundle.answer)
    else:
        st.info(bundle.answer)

    if not bundle.matches:
        return

    st.write('### Sources')
    for index, match in enumerate(bundle.matches, start=1):
        file_name = match.metadata.get('file_name', 'Unknown file')
        page_number = match.metadata.get('page_number')
        title = f'{index}. {file_name}'
        if page_number:
            title += f' (page {page_number})'

        with st.expander(title, expanded=index == 1):
            st.caption(f"Distance: {match.distance:.4f} | Chunk ID: {match.chunk_id}")
            st.write(match.text)


def main() -> None:
    default_config = load_config()
    initialize_settings(default_config)
    config = get_active_config(default_config)

    vector_store_error: str | None = None
    vector_store: PersistentVectorStore | None = None
    try:
        vector_store = get_fresh_vector_store(config)
    except Exception as exc:
        vector_store_error = str(exc)

    st.title('Personal RAG')
    st.write(
        'Upload `pdf`, `docx`, `txt`, or `md` files, ingest them into a persistent vector database with Ollama '
        'embeddings, and ask questions answered by an Ollama chat model over retrieved context.'
    )
    st.caption('This is now an Ollama-backed RAG pipeline: embedding, retrieval, and LLM generation are local to Ollama.')

    render_sidebar(default_config, config, vector_store)

    if vector_store_error:
        st.error(f'Vector store initialization failed: {vector_store_error}')
        st.stop()

    ingest_tab, ask_tab = st.tabs(['Ingest Documents', 'Ask Questions'])

    with ingest_tab:
        st.subheader('Ingest Documents')
        with st.form('ingestion-form'):
            uploaded_files = st.file_uploader(
                'Select one or more documents',
                type=['pdf', 'docx', 'txt', 'md'],
                accept_multiple_files=True,
            )
            ingest_clicked = st.form_submit_button('Ingest Files', use_container_width=True)

        if ingest_clicked:
            if not uploaded_files:
                st.warning('Choose at least one file before ingesting.')
            else:
                with st.spinner('Extracting text, generating Ollama embeddings, and writing to Chroma...'):
                    summary = ingest_uploaded_files(uploaded_files, config, vector_store)
                st.session_state['last_ingestion_summary'] = summary

        render_ingestion(st.session_state.get('last_ingestion_summary'))
        render_index_manager(vector_store)

    with ask_tab:
        st.subheader('Ask Questions')
        with st.form('question-form'):
            question = st.text_area(
                'Ask a question about the indexed documents',
                height=140,
                placeholder='What are the main topics covered in these documents?',
            )
            ask_clicked = st.form_submit_button('Ask', use_container_width=True)

        if ask_clicked:
            with st.spinner('Retrieving context and asking Ollama...'):
                bundle = answer_question(
                    question,
                    vector_store,
                    config.top_k,
                    config.ollama_base_url,
                    config.ollama_chat_model,
                    config.ollama_timeout_seconds,
                )
            st.session_state['last_answer_bundle'] = bundle

        render_answer(st.session_state.get('last_answer_bundle'))


if __name__ == '__main__':
    main()

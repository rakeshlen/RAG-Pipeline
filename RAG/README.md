# RAG Pipeline

A local Retrieval-Augmented Generation (RAG) retrieval pipeline built with LangChain, Hugging Face sentence transformers, and FAISS.

Place PDF, text, or Markdown documents in the `data/` directory. The pipeline loads and chunks them, creates semantic embeddings, stores them in a local vector index, and retrieves the most relevant chunks for a query.

This repository implements the retrieval portion of RAG. It does not call an LLM or generate answer text.

## How It Works

```text
PDF / TXT / MD
      |
      v
Document loader
      |
      v
Text chunks
      |
      v
Hugging Face embeddings
      |
      v
FAISS vector index
      |
      v
Query -> embedding -> ranked document chunks
```

The default workflow is:

1. Load documents from `data/`.
2. Split document text into overlapping chunks.
3. Convert chunks to 384-dimensional embeddings.
4. Build and save a FAISS index in `vectorstore/faiss_index/`.
5. Convert a search query to the same embedding format.
6. Return the most similar document chunks.

For a detailed explanation, see [CONCEPTS.md](CONCEPTS.md).

## Technology

| Component | Technology |
| --- | --- |
| Document loading | LangChain loaders |
| Text splitting | LangChain recursive character splitter |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector search | FAISS |
| Configuration | Python and `.env` |
| Interface | Command-line Python scripts |
| Testing | pytest |

## Features

- Recursive loading from `data/`
- PDF, TXT, and Markdown support
- Configurable chunk size and overlap
- Local FAISS vector index
- Interactive command-line search
- Unit and integration tests

## Requirements

- Python 3.9 or newer
- At least 4 GB of RAM for the default embedding model
- Internet access during the first model download

## Installation

```bash
python -m venv venv
source venv/bin/activate

# Windows:
# venv\Scripts\activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

Place documents in `data/`, then build the index:

```bash
python main.py
```

Search the saved index interactively:

```bash
python query_interface.py
```

Within the search interface:

- Enter a query to search.
- Use `results:N query` to change the number of results.
- Enter `help`, `quit`, or `exit` for commands.

Example search:

```text
Enter your query: What is RAG?

--- Result 1 ---
Content: RAG is a machine learning technique that combines retrieval and generation...
Metadata: {'source': 'data/sample_document.md'}
```

Retrieval results depend on the source documents and embedding model. A matching chunk is not guaranteed to contain the complete answer.

Environment variables are optional:

```bash
cp .env.example .env
```

The `.env` file is ignored by Git and may contain private credentials. Never commit API keys or tokens.

## Configuration

Edit [config.py](config.py) to change:

- `EMBEDDING_MODEL`
- `CHUNK_SIZE`
- `CHUNK_OVERLAP`
- `SUPPORTED_EXTENSIONS`
- `LOG_LEVEL`
- Data and vector index paths

The default embedding model is `sentence-transformers/all-MiniLM-L6-v2`.

## Testing

```bash
python -m pip install pytest pytest-cov
python -m pytest tests/ -v
```

Some tests download the embedding model on first use. They require network access and may take additional time.

## Project Structure

```text
RAG/
├── src/
│   ├── document_loader.py
│   └── vector_store.py
├── data/
├── tests/
├── vectorstore/
├── main.py
├── query_interface.py
├── config.py
├── requirements.txt
├── pyproject.toml
├── CONCEPTS.md
└── README.md
```

Generated indexes and logs are local data. Do not publish them if they contain private or sensitive documents.

## Limitations

- Retrieval similarity does not guarantee factual correctness.
- PDF text extraction can lose formatting or produce incorrect text.
- Indexes must be rebuilt after changing the embedding model or source documents.
- This project does not implement document access controls or response generation.

See [CONCEPTS.md](CONCEPTS.md) for the retrieval workflow and core concepts.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).

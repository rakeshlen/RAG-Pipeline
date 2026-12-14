# RAG Pipeline Concepts

This document explains the retrieval pipeline implemented in this repository.

## How RAG Works

Retrieval-Augmented Generation (RAG) combines information retrieval with language generation:

1. Documents are loaded and split into chunks.
2. Each chunk is converted into an embedding.
3. Embeddings are stored in a vector index.
4. A query is converted into an embedding.
5. The index returns the most similar chunks.
6. An optional language model uses those chunks as context to produce an answer.

```text
Document files
     |
     v
Load and split
     |
     v
Create embeddings
     |
     v
FAISS vector index
     |
     +----------------------+
                            |
User query -> Embedding -> Retrieve similar chunks
                                  |
                                  v
                            Optional LLM
                                  |
                                  v
                               Answer
```

This project currently provides document loading, chunking, embeddings, FAISS indexing, persistence, and similarity search. Generation with a language model is not included in the main pipeline.

## Core Components

### Document Loader

The document loader supports:

- PDF (`.pdf`)
- Plain text (`.txt`)
- Markdown (`.md`)

Files are loaded recursively from the `data/` directory. Invalid, unreadable, or unsupported files are skipped with an error written to the application log.

### Chunking

Chunking divides documents into sections that can be embedded and retrieved independently.

The default configuration uses:

- Chunk size: 1000 characters
- Chunk overlap: 200 characters

Overlap preserves context when a sentence or idea spans a boundary. Chunk size should be adjusted based on document structure and the embedding model.

### Embeddings

Embeddings are numerical representations of text meaning. The default model is `sentence-transformers/all-MiniLM-L6-v2`, which produces 384-dimensional vectors.

Text with similar meaning normally produces vectors that are close together in vector space. An embedding represents semantic patterns learned by the model; it is not an exact or complete representation of every fact in the text.

### Vector Store

FAISS stores the embeddings and performs similarity search. FAISS must be configured with the same embedding model used to create it. The index is saved locally and can be loaded again instead of being rebuilt.

This repository uses local FAISS storage. Generated indexes may contain sensitive document text as metadata and should not be published if the source documents are private.

### Retrieval

For a query:

1. The query is converted with the embedding model.
2. FAISS compares it with stored embeddings.
3. The closest chunks are returned.

The `k` parameter controls how many chunks are returned. Retrieval does not verify that a result is correct. Chunk quality, model choice, and query wording all affect results.

## RAG Compared with Direct Generation

| Direct language-model generation | RAG |
| --- | --- |
| Uses knowledge available to the model | Uses retrieved project documents |
| May need retraining or fine-tuning to reflect new facts | Can reflect new documents after re-indexing |
| Does not provide source context by default | Can return the matching document chunks |
| May produce unsupported answers | Retrieval can improve grounding, but does not guarantee correct answers |

RAG reduces dependence on model memory, but it does not eliminate hallucinations. An answer generator can still ignore, misinterpret, or combine retrieved content incorrectly.

## Example

Suppose a knowledge base contains an employee handbook.

```text
Query:
"How many vacation days do employees receive?"

1. Embed the query.
2. Retrieve the most relevant handbook chunks.
3. Pass the query and chunks to an application or LLM.
4. Produce an answer with a source reference if the application supports citations.
```

```text
Grounded answer:
"According to the employee handbook, employees receive 20 vacation days."

Source:
"Employees receive 20 vacation days each calendar year."
```

The example score or source should be verified against the actual content. Retrieval results can include partial or misleading context.

## Semantic Search

Semantic search compares meanings rather than only matching exact keywords.

For example:

```text
Query: "How do I train a machine learning model?"

Likely semantic matches:
- "Steps for fitting and evaluating an ML model"
- "Supervised learning and model training"
- "Preparing data for a classifier"

Potentially irrelevant keyword-only match:
- "A page containing the word training in an unrelated context"
```

Semantic search is useful for paraphrased queries, but exact keyword search may still be preferable for identifiers, names, error codes, or product numbers.

## Limitations

- Retrieval quality depends on chunk size and document structure.
- Important details may be split across chunks.
- Embeddings do not understand facts outside their learned representation.
- Similarity does not guarantee relevance or correctness.
- PDF extraction may lose formatting or produce incorrect text.
- Large indexes require more memory and storage.
- Repeatedly indexing the same documents replaces or rebuilds the local index.
- A language model should be limited to retrieved context and should identify when no sufficient context is available.

## Project Flow

```text
main.py
  |
  +-> process_documents()
  |     |
  |     +-> load documents
  |     +-> split documents
  |
  +-> create_embeddings()
  |
  +-> create_vector_store()
  |     |
  |     +-> build FAISS index
  |     +-> save index
  |
  +-> search_documents()
        |
        +-> return ranked chunks
```

Run the retrieval pipeline with:

```bash
python main.py
```

Search the existing index interactively with:

```bash
python query_interface.py
```

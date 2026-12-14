"""
Vector store management using FAISS
"""
import logging
from pathlib import Path
from typing import List, Optional
from langchain.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)

def create_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """
    Create embeddings model
    
    Args:
        model_name: Name of the embedding model from HuggingFace
        
    Returns:
        HuggingFaceEmbeddings instance
    """
    logger.info(f"Loading embedding model: {model_name}")
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return embeddings

def create_vector_store(
    documents: List[Document],
    embeddings,
    vectorstore_path: Path
) -> FAISS:
    """
    Create FAISS vector store from documents
    
    Args:
        documents: List of documents to index
        embeddings: Embeddings model
        vectorstore_path: Path to save the vector store
        
    Returns:
        FAISS vector store instance
    """
    if not documents:
        raise ValueError("No documents provided to create vector store")
    
    logger.info(f"Creating vector store with {len(documents)} documents...")
    
    # Create FAISS vector store
    vector_store = FAISS.from_documents(documents, embeddings)
    
    # Save to disk
    vectorstore_path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(vectorstore_path))
    logger.info(f"Vector store saved to: {vectorstore_path}")
    
    return vector_store

def load_vector_store(
    vectorstore_path: Path,
    embeddings
) -> Optional[FAISS]:
    """
    Load existing FAISS vector store
    
    Args:
        vectorstore_path: Path to saved vector store
        embeddings: Embeddings model
        
    Returns:
        FAISS vector store instance
    """
    if not vectorstore_path.exists():
        logger.error(f"Vector store not found at: {vectorstore_path}")
        return None
    
    logger.info(f"Loading vector store from: {vectorstore_path}")
    vector_store = FAISS.load_local(
        str(vectorstore_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    
    return vector_store

def search_documents(
    vector_store: FAISS,
    query: str,
    k: int = 5
) -> List[Document]:
    """
    Search for documents similar to query
    
    Args:
        vector_store: FAISS vector store
        query: Query text
        k: Number of results to return
        
    Returns:
        List of similar documents
    """
    logger.info(f"Searching for: '{query}'")
    results = vector_store.similarity_search(query, k=k)
    return results

def search_with_scores(
    vector_store: FAISS,
    query: str,
    k: int = 5
) -> List[tuple]:
    """
    Search for documents with similarity scores
    
    Args:
        vector_store: FAISS vector store
        query: Query text
        k: Number of results to return
        
    Returns:
        List of (document, score) tuples
    """
    logger.info(f"Searching for: '{query}' with scores")
    results = vector_store.similarity_search_with_score(query, k=k)
    return results

"""
Document loading and processing module
"""
import logging
from pathlib import Path
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)

def load_documents(data_dir: Path, supported_extensions: List[str]) -> List[Document]:
    """
    Load documents from directory
    
    Args:
        data_dir: Path to directory containing documents
        supported_extensions: List of supported file extensions
        
    Returns:
        List of loaded documents
    """
    documents = []
    
    if not data_dir.exists():
        logger.warning(f"Data directory {data_dir} does not exist")
        return documents
    
    for file_path in data_dir.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
            try:
                logger.info(f"Loading document: {file_path}")
                
                if file_path.suffix.lower() == ".pdf":
                    loader = PyPDFLoader(str(file_path))
                    docs = loader.load()
                else:  # .txt, .md
                    loader = TextLoader(str(file_path), encoding="utf-8")
                    docs = loader.load()
                
                documents.extend(docs)
                logger.info(f"Successfully loaded: {file_path}")
                
            except (OSError, UnicodeDecodeError, ValueError, PdfReadError) as exc:
                logger.error("Error loading %s: %s", file_path, exc)
    
    return documents

def split_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Split documents into smaller chunks
    
    Args:
        documents: List of documents to split
        chunk_size: Size of each chunk
        chunk_overlap: Overlap between chunks
        
    Returns:
        List of split documents
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    
    split_docs = text_splitter.split_documents(documents)
    logger.info(f"Split {len(documents)} documents into {len(split_docs)} chunks")
    
    return split_docs

def process_documents(
    data_dir: Path,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    supported_extensions: List[str] = None
) -> List[Document]:
    """
    Complete pipeline: load and split documents
    
    Args:
        data_dir: Path to directory containing documents
        chunk_size: Size of each chunk
        chunk_overlap: Overlap between chunks
        supported_extensions: List of supported file extensions
        
    Returns:
        List of processed documents
    """
    if supported_extensions is None:
        supported_extensions = [".pdf", ".txt", ".md"]
    
    # Load documents
    documents = load_documents(data_dir, supported_extensions)
    
    if not documents:
        logger.warning("No documents loaded!")
        return []
    
    # Split documents
    split_docs = split_documents(documents, chunk_size, chunk_overlap)
    
    return split_docs

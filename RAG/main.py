"""
Main script for RAG Pipeline
"""
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.document_loader import process_documents
from src.vector_store import create_embeddings, create_vector_store, search_documents
import config

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """
    Main RAG pipeline execution
    """
    logger.info("=" * 50)
    logger.info("RAG Pipeline Started")
    logger.info("=" * 50)
    
    # Step 1: Process documents
    logger.info("\nStep 1: Processing documents...")
    documents = process_documents(
        data_dir=config.DATA_DIR,
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        supported_extensions=config.SUPPORTED_EXTENSIONS
    )
    
    if not documents:
        logger.warning("No documents found. Please add documents to the 'data' folder.")
        logger.info("Supported formats: .pdf, .txt, .md")
        return
    
    logger.info(f"Processed {len(documents)} document chunks")
    
    # Step 2: Create embeddings
    logger.info("\nStep 2: Creating embeddings...")
    embeddings = create_embeddings(config.EMBEDDING_MODEL)
    
    # Step 3: Create vector store
    logger.info("\nStep 3: Creating vector store...")
    vector_store = create_vector_store(documents, embeddings, config.FAISS_INDEX_PATH)
    
    # Step 4: Test search
    logger.info("\nStep 4: Testing search functionality...")
    test_queries = [
        "What is the main topic?",
        "Tell me about the contents"
    ]
    
    for query in test_queries:
        logger.info(f"\nQuery: '{query}'")
        results = search_documents(vector_store, query, k=3)
        
        for i, doc in enumerate(results, 1):
            logger.info(f"  Result {i}: {doc.page_content[:100]}...")
    
    logger.info("\n" + "=" * 50)
    logger.info("RAG Pipeline Completed Successfully!")
    logger.info("=" * 50)

if __name__ == "__main__":
    main()

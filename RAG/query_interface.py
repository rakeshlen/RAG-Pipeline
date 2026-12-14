#!/usr/bin/env python
"""
Interactive query interface for RAG Pipeline
Allows users to search the vector store and retrieve relevant documents
"""

import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.vector_store import (
    create_embeddings,
    load_vector_store,
    search_documents
)
import config

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def interactive_search():
    """
    Start an interactive search session
    """
    logger.info("=" * 60)
    logger.info("RAG Pipeline - Interactive Query Interface")
    logger.info("=" * 60)
    
    # Check if vector store exists
    if not config.FAISS_INDEX_PATH.exists():
        logger.error(
            f"Vector store not found at {config.FAISS_INDEX_PATH}. "
            "Please run 'python main.py' first to create the vector store."
        )
        return
    
    # Load embeddings and vector store
    logger.info("Loading embeddings model...")
    embeddings = create_embeddings(config.EMBEDDING_MODEL)
    
    logger.info("Loading vector store...")
    vector_store = load_vector_store(config.FAISS_INDEX_PATH, embeddings)
    
    if vector_store is None:
        logger.error("Failed to load vector store")
        return
    
    logger.info("\nVector store loaded successfully!")
    logger.info(f"Embedding model: {config.EMBEDDING_MODEL}")
    logger.info("\nCommands:")
    logger.info("  Type your query and press Enter to search")
    logger.info("  Type 'quit' or 'exit' to quit")
    logger.info("  Type 'help' for more commands")
    logger.info("-" * 60)
    
    while True:
        try:
            query = input("\nEnter your query: ").strip()
            
            if not query:
                print("Query cannot be empty!")
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                logger.info("Thank you for using RAG Pipeline!")
                break
            
            if query.lower() == 'help':
                print_help()
                continue
            
            # Parse optional parameters
            k = 5  # default number of results
            if ':' in query and query.split(':')[0].lower() == 'results':
                try:
                    k = int(query.split(':')[1].split()[0])
                    query = ' '.join(query.split()[1:])
                except (ValueError, IndexError):
                    pass
            
            # Perform search
            logger.info("\nSearching for: '%s'", query)
            results = search_documents(vector_store, query, k=k)
            
            if not results:
                print("No relevant documents found.")
                continue
            
            print(f"\nFound {len(results)} relevant result(s):\n")
            
            for i, doc in enumerate(results, 1):
                print(f"--- Result {i} ---")
                content_preview = doc.page_content[:300]
                print(f"Content: {content_preview}...")
                if hasattr(doc, 'metadata'):
                    print(f"Metadata: {doc.metadata}")
                print()
        
        except KeyboardInterrupt:
            print("\n\nInterrupted by user.")
            logger.info("Interactive session ended by user.")
            break
        except Exception as e:
            logger.error(f"Error during search: {str(e)}")
            print(f"An error occurred: {str(e)}")


def print_help():
    """
    Print help information
    """
    help_text = """
╔════════════════════════════════════════════════════════════╗
║          RAG Pipeline Query Interface - Help              ║
╚════════════════════════════════════════════════════════════╝

BASIC USAGE:
  - Type your query and press Enter to search
  - Results will show the most relevant documents

ADVANCED COMMANDS:
  results:N "query"  - Retrieve N results instead of default 5
                      Example: results:10 machine learning basics
  
  help              - Show this help message
  quit/exit/q       - Exit the program

EXAMPLES:
  > What is machine learning?
  > benefits of artificial intelligence
  > results:10 how to get started with RAG
  > explain transformers in NLP

TIPS:
  - More specific queries yield better results
  - Use keywords relevant to your documents
  - If no results found, try different keywords
  - Results are ranked by similarity score

For more information, see README.md
═════════════════════════════════════════════════════════════
    """
    print(help_text)


if __name__ == "__main__":
    interactive_search()

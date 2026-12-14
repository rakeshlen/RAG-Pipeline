"""
Unit tests for vector_store module
"""
import sys
from pathlib import Path
import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.vector_store import create_embeddings
from langchain.schema import Document


class TestEmbeddings:
    """Test embedding functionality"""
    
    def test_create_embeddings_returns_model(self):
        """Test that create_embeddings returns an embeddings model"""
        embeddings = create_embeddings("sentence-transformers/all-MiniLM-L6-v2")
        assert embeddings is not None
        assert hasattr(embeddings, 'embed_documents')
    
    def test_embeddings_dimension(self):
        """Test that embeddings have correct dimension"""
        embeddings = create_embeddings("sentence-transformers/all-MiniLM-L6-v2")
        
        # Test embedding a single query
        embedded = embeddings.embed_query("test query")
        assert isinstance(embedded, list)
        assert len(embedded) == 384  # MiniLM has 384 dimensions
    
    def test_embeddings_consistency(self):
        """Test that same query produces same embedding"""
        embeddings = create_embeddings("sentence-transformers/all-MiniLM-L6-v2")
        
        query = "machine learning is important"
        embedding1 = embeddings.embed_query(query)
        embedding2 = embeddings.embed_query(query)
        
        # Embeddings should be identical
        assert embedding1 == embedding2
    
    def test_embeddings_documents(self):
        """Test embedding multiple documents"""
        embeddings = create_embeddings("sentence-transformers/all-MiniLM-L6-v2")
        
        docs = [
            "The quick brown fox",
            "Jumps over the lazy dog",
            "Python is great for machine learning"
        ]
        
        embedded = embeddings.embed_documents(docs)
        assert len(embedded) == 3
        assert all(len(e) == 384 for e in embedded)


class TestVectorStore:
    """Test vector store functionality"""
    
    def test_vector_store_import(self):
        """Test that FAISS can be imported"""
        try:
            from src.vector_store import FAISS
            assert FAISS is not None
        except ImportError:
            pytest.skip("FAISS not installed")
    
    def test_search_similarity(self):
        """Test that similar documents are found"""
        # This is a basic integration test
        try:
            from src.vector_store import create_embeddings, FAISS
            
            embeddings = create_embeddings("sentence-transformers/all-MiniLM-L6-v2")
            
            docs = [
                Document(page_content="Python is a programming language"),
                Document(page_content="Dogs are loyal animals"),
                Document(page_content="Machine learning uses Python"),
                Document(page_content="Cats are independent animals"),
            ]
            
            # Create vector store
            vector_store = FAISS.from_documents(docs, embeddings)
            
            # Search for something related to Python
            results = vector_store.similarity_search("programming", k=2)
            
            assert len(results) > 0
            # The most relevant result should be about Python
            assert any("Python" in doc.page_content for doc in results[:1])
            
        except ImportError:
            pytest.skip("Required modules not installed")

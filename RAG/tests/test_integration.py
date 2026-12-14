"""
Integration tests for the RAG pipeline
"""
import sys
from pathlib import Path
import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestPipelineIntegration:
    """Test the complete RAG pipeline"""
    
    def test_pipeline_imports(self):
        """Test that all pipeline modules can be imported"""
        try:
            from src.document_loader import process_documents
            from src.vector_store import (
                create_embeddings,
                create_vector_store,
                search_documents
            )
            import config
            assert all([process_documents, create_embeddings, config])
        except ImportError as e:
            pytest.fail(f"Failed to import pipeline modules: {e}")
    
    def test_config_paths_exist_or_can_be_created(self):
        """Test that config defines valid paths"""
        import config
        
        # Paths should be Path objects
        assert isinstance(config.DATA_DIR, Path)
        assert isinstance(config.VECTORSTORE_DIR, Path)
        assert isinstance(config.LOGS_DIR, Path)
        
        # After import, directories should be created
        assert config.DATA_DIR.exists() or config.DATA_DIR.parent.exists()
        assert config.VECTORSTORE_DIR.exists() or config.VECTORSTORE_DIR.parent.exists()
        assert config.LOGS_DIR.exists() or config.LOGS_DIR.parent.exists()
    
    def test_config_parameters(self):
        """Test that config has required parameters"""
        import config
        
        assert hasattr(config, 'EMBEDDING_MODEL')
        assert hasattr(config, 'EMBEDDING_DIMENSION')
        assert hasattr(config, 'CHUNK_SIZE')
        assert hasattr(config, 'CHUNK_OVERLAP')
        assert hasattr(config, 'LOG_LEVEL')
        
        # Check parameter types
        assert isinstance(config.CHUNK_SIZE, int)
        assert isinstance(config.CHUNK_OVERLAP, int)
        assert config.CHUNK_SIZE > 0
        assert config.CHUNK_OVERLAP >= 0


class TestConfigValues:
    """Test configuration values"""
    
    def test_embedding_dimension(self):
        """Test that embedding dimension matches model"""
        import config
        # MiniLM-L6-v2 should have 384 dimensions
        assert config.EMBEDDING_DIMENSION == 384
    
    def test_chunk_parameters(self):
        """Test that chunk parameters are reasonable"""
        import config
        
        # Chunk overlap should not exceed chunk size
        assert config.CHUNK_OVERLAP < config.CHUNK_SIZE
        
        # Both should be positive
        assert config.CHUNK_SIZE > 0
        assert config.CHUNK_OVERLAP >= 0
    
    def test_supported_extensions(self):
        """Test that supported extensions are configured"""
        import config
        
        assert hasattr(config, 'SUPPORTED_EXTENSIONS')
        assert isinstance(config.SUPPORTED_EXTENSIONS, list)
        assert len(config.SUPPORTED_EXTENSIONS) > 0
        
        # Should support common formats
        assert '.txt' in config.SUPPORTED_EXTENSIONS or '.md' in config.SUPPORTED_EXTENSIONS

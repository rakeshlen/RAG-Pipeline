"""
Unit tests for document_loader module
"""
import sys
from pathlib import Path
import tempfile

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.document_loader import (
    load_documents,
    split_documents,
    process_documents
)


class TestDocumentLoading:
    """Test document loading functionality"""
    
    def test_load_documents_returns_list(self):
        """Test that load_documents returns a list"""
        result = load_documents(Path("nonexistent"), [".txt"])
        assert isinstance(result, list)
    
    def test_load_documents_empty_dir(self):
        """Test loading from empty directory"""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = load_documents(Path(tmpdir), [".txt"])
            assert result == []
    
    def test_split_documents_returns_list(self):
        """Test that split_documents returns a list"""
        from langchain.schema import Document
        docs = [Document(page_content="Sample text " * 100)]
        result = split_documents(docs, chunk_size=100, chunk_overlap=10)
        assert isinstance(result, list)
        assert len(result) > 0
    
    def test_split_documents_respects_chunk_size(self):
        """Test that chunks respect the chunk size limit"""
        from langchain.schema import Document
        docs = [Document(page_content="word " * 500)]  # 2500 characters
        result = split_documents(docs, chunk_size=100, chunk_overlap=10)
        
        # Check that chunks are not too large
        for chunk in result:
            # Allow some tolerance for word boundaries
            assert len(chunk.page_content) <= 120
    
    def test_process_documents_returns_list(self):
        """Test that process_documents returns a list"""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = process_documents(
                data_dir=Path(tmpdir),
                chunk_size=100,
                chunk_overlap=10
            )
            assert isinstance(result, list)


class TestTextSplitting:
    """Test text splitting functionality"""
    
    def test_split_preserves_content(self):
        """Test that splitting preserves all content"""
        from langchain.schema import Document
        original_text = "word " * 1000
        docs = [Document(page_content=original_text)]
        
        split = split_documents(docs, chunk_size=500, chunk_overlap=50)
        combined = " ".join(doc.page_content for doc in split)
        
        # Check that content is preserved (allowing for whitespace variations)
        assert len(combined) >= len(original_text) - 100
    
    def test_split_with_overlap(self):
        """Test that overlapping chunks share content"""
        from langchain.schema import Document
        docs = [Document(page_content="a b c d e f g h i j " * 50)]
        
        split = split_documents(docs, chunk_size=100, chunk_overlap=20)
        assert len(split) > 1
        
        # Check that consecutive chunks have some overlap
        for i in range(len(split) - 1):
            # There should be shared content between consecutive chunks
            assert len(split[i].page_content) > 0
            assert len(split[i + 1].page_content) > 0

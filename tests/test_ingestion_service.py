import tempfile
from pathlib import Path

from app.ingestion.ingestion_service import IngestionService
from app.ingestion.file_utils import FileHasher
from app.ingestion.document_registry import DocumentRegistry
from app.embeddings.embedder import Embedder
from app.retrieval.vector_store import VectorStore


def run_tests():

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_path = Path(temp_dir)
        vector_store=None

        # Initialize dependencies
        try:
            hasher = FileHasher()
            
            registry = DocumentRegistry(
                str(temp_path / "registry.db")
            )
    
            embedder = Embedder()
            embedder.load_model()
    
            vector_store = VectorStore(
                persist_dir=str(temp_path / "chroma_db")
            )
            vector_store.initialize()
    
            service = IngestionService(
                file_hasher=hasher,
                document_registry=registry,
                embedder=embedder,
                vector_store=vector_store
            )
    
            # Create sample PDF/TXT files
            txt_file = temp_path / "sample.txt"
            txt_file.write_text(
                "Machine learning is a branch of artificial intelligence. "
                "It allows computers to learn patterns from data. "
                "Neural networks are commonly used in deep learning.",
                encoding="utf-8"
            )
    
            print("\n========== TXT INGESTION TEST ==========")
    
            # Test 1: Successful TXT ingestion
            result = service.ingest_file(txt_file)
    
            assert result["success"] is True
            assert result["chunk_count"] > 0
    
            file_hash = hasher.calculate_file_hash(str(txt_file))
    
            document = registry.get_document(file_hash)
    
            assert document is not None
            assert document["status"] == "completed"
    
            print("TXT ingestion successful")
    
            # Test 2: Duplicate upload
            result = service.ingest_file(txt_file)
    
            assert result["success"] is False
    
            print("Duplicate detection successful")
    
            # Test 3: Unsupported file format
            unsupported_file = temp_path / "sample.docx"
            unsupported_file.write_text("Test content")
    
            try:
                service.ingest_file(unsupported_file)
                assert False, "Expected ValueError"
            except ValueError:
                print("Unsupported format validation successful")
    
            # Test 4: Missing file
            missing_file = temp_path / "missing.txt"
    
            try:
                service.ingest_file(missing_file)
                assert False, "Expected FileNotFoundError"
            except FileNotFoundError:
                print("Missing file validation successful")
    
            print("\n========== ALL TESTS PASSED ==========")

        finally:
            if vector_store is not None:
                vector_store.close()

if __name__ == "__main__":
    run_tests()
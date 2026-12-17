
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

        service = IngestionService(
            file_hasher=FileHasher(),
            document_registry=DocumentRegistry(
                str(temp_path / "registry.db")
            ),
            embedder=Embedder(),
            vector_store=VectorStore(
                persist_dir=str(temp_path / "chroma_db")
            )
        )

        # Create two different TXT files
        file1 = temp_path / "sample1.txt"
        file1.write_text(
            "Machine learning helps computers learn patterns from data. "
            "Neural networks are used in deep learning applications.",
            encoding="utf-8"
        )

        file2 = temp_path / "sample2.txt"
        file2.write_text(
            "Python is a programming language used for software development. "
            "It supports object oriented programming.",
            encoding="utf-8"
        )

        print("\n========== DETERMINISTIC ID TESTS ==========")

        # Test 1: Same file, multiple processing attempts
        hash1 = service.file_hasher.calculate_file_hash(str(file1))

        documents_1 = service._process_document(file1)
        documents_2 = service._process_document(file1)

        documents_1 = service._assign_chunk_ids(documents_1, hash1)
        documents_2 = service._assign_chunk_ids(documents_2, hash1)

        ids_1 = [doc["id"] for doc in documents_1]
        ids_2 = [doc["id"] for doc in documents_2]

        assert ids_1 == ids_2
        print("Same file produces identical IDs: PASSED")

        # Test 2: Different files produce different IDs
        hash2 = service.file_hasher.calculate_file_hash(str(file2))

        documents_3 = service._process_document(file2)
        documents_3 = service._assign_chunk_ids(documents_3, hash2)

        ids_3 = [doc["id"] for doc in documents_3]

        assert set(ids_1).isdisjoint(set(ids_3))
        print("Different files produce different IDs: PASSED")

        # Test 3: IDs are unique within a document
        assert len(ids_1) == len(set(ids_1))
        print("Chunk IDs are unique: PASSED")

        # Test 4: IDs follow expected format
        for index, chunk_id in enumerate(ids_1):
            assert chunk_id == f"{hash1}_chunk_{index}"

        print("Chunk ID format is correct: PASSED")

        print("\n========== ALL TESTS PASSED ==========")


if __name__ == "__main__":
    run_tests()


import tempfile
from pathlib import Path

from app.ingestion.document_registry import DocumentRegistry


with tempfile.TemporaryDirectory() as temp_dir:

    db_path = str(Path(temp_dir) / "test_registry.db")
    registry = DocumentRegistry(db_path)

    file_hash = "abc123"
    file_name = "machine_learning.pdf"
    file_path = "uploads/machine_learning.pdf"

    # 1. Register a new document
    result = registry.register_document(
        file_hash, file_name, file_path
    )
    assert result is True
    print("New document registration passed!")

    # 2. Check duplicate while processing
    assert registry.check_duplicate(file_hash) is False
    print("Processing status check passed!")

    # 3. Mark document as completed
    result = registry.update_status(file_hash, "completed")
    assert result is True
    print("Status update passed!")

    # 4. Check completed document
    assert registry.check_duplicate(file_hash) is True
    print("Duplicate detection passed!")

    # 5. Try registering the same completed document
    result = registry.register_document(
        file_hash, file_name, file_path
    )
    assert result is False
    print("Duplicate registration prevention passed!")

    # 6. Retrieve document
    document = registry.get_document(file_hash)

    assert document is not None
    assert document["file_hash"] == file_hash
    assert document["status"] == "completed"
    print("Document retrieval passed!")

    # 7. Mark document as failed and retry
    registry.update_status(file_hash, "failed")

    result = registry.register_document(
        file_hash, file_name, file_path
    )

    assert result is True
    assert registry.get_document(file_hash)["status"] == "processing"
    print("Failed document retry passed!")

    # 8. Delete document
    result = registry.delete_document(file_hash)

    assert result is True
    assert registry.get_document(file_hash) is None
    print("Document deletion passed!")

print("\n========== DOCUMENT REGISTRY TESTS PASSED ==========")

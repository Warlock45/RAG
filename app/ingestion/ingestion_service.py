from pathlib import Path

from app.ingestion.file_utils import FileHasher
from app.ingestion.document_registry import DocumentRegistry
from app.ingestion.document_loader import PDFContentExtractor, TextProcessor

from app.embeddings.embedder import Embedder
from app.retrieval.vector_store import VectorStore

class IngestionService:

    def __init__(
        self,
        file_hasher: FileHasher,
        document_registry: DocumentRegistry,
        embedder: Embedder,
        vector_store: VectorStore
    ):
        self.file_hasher = file_hasher
        self.document_registry = document_registry
        self.embedder = embedder
        self.vector_store = vector_store

    def ingest_file(self, file_path):
        file_path = Path(file_path)

        # 1. Validate file
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        if file_path.suffix.lower() not in {".pdf", ".txt"}:
            raise ValueError("Unsupported file format. Only PDF and TXT are supported.")

        # 2. Calculate file hash
        file_hash = self.file_hasher.calculate_file_hash(str(file_path))
        file_name = file_path.name

        # 3. Register document
        registration = self.document_registry.register_document(
            file_hash,
            file_name,
            str(file_path)
        )

        if not registration:
            return {
                "success": False,
                "message": "File already registered or currently being processed.",
                "file_hash": file_hash
            }

        try:
            # 4. Extract and chunk document
            documents = self._process_document(file_path)


            if not documents:
                raise ValueError("No document content extracted from file.")

            documents = self._assign_chunk_ids(documents, file_hash)

            # 5. Generate embeddings
            embeddings = self._generate_embeddings(documents)

            # 6. Store documents in ChromaDB
            stored_docs = self._store_documents(documents, embeddings)

            # 7. Mark document as completed
            self.document_registry.update_status(file_hash, "completed")

            return {
                "success": True,
                "message": "Document ingested successfully.",
                "file_name": file_name,
                "file_hash": file_hash,
                "chunk_count": len(documents),
                "storage_result": stored_docs
            }

        except Exception:
            # 8. Mark failed ingestion
            self.document_registry.update_status(file_hash, "failed")
            raise

    def _process_document(self, file_path):
        file_path=Path(file_path)
        extension=file_path.suffix.lower()

        if extension==".pdf":
            extractor = PDFContentExtractor(str(file_path))
            documents = extractor.create_documents()

        elif extension == ".txt":
            processor = TextProcessor()
            documents = processor.process_text_file(str(file_path))

        else:
            raise ValueError("Unsupported file format")
        return documents

    def _generate_embeddings(self, documents):

        texts=[doc["content"] for doc in documents]
        return self.embedder.generate_embeddings(texts)

    def _store_documents(self, documents, embeddings):
        # Store chunks and embeddings in ChromaDB
        return self.vector_store.add_documents(documents,embeddings)

    def _assign_chunk_ids(self, documents, file_hash):
        if not isinstance(file_hash, str) or not file_hash.strip():
            raise ValueError("Invalid file hash")

        for index, document in enumerate(documents):
            document["id"] = f"{file_hash}_chunk_{index}"

        return documents

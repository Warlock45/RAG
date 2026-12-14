
import os
import uuid

import chromadb


class VectorStore:
    """Manage document storage and retrieval using ChromaDB."""

    def __init__(
        self,
        persist_dir: str = "./chroma_db",
        collection_name: str = "rag_collection"
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        self.client = None
        self.collection = None

    def initialize(self):
        """Initialize ChromaDB and load or create the collection."""

        try:
            os.makedirs(self.persist_dir, exist_ok=True)

            self.client = chromadb.PersistentClient(
                path=self.persist_dir
            )

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )

            print(
                f"Vector store initialized. "
                f"Existing documents: {self.collection.count()}"
            )

        except Exception as e:
            print(f"Failed to initialize vector store: {e}")
            raise

    def add_documents(self, documents, embeddings):
        """Add document chunks and their embeddings to ChromaDB."""

        if self.collection is None:
            raise RuntimeError("Vector store is not initialized.")

        if not documents:
            return {
                "added_count": 0,
                "total_documents": self.collection.count(),
                "message": "No documents to add"
            }

        if len(documents) != len(embeddings):
            raise ValueError(
                "Number of documents must match number of embeddings."
            )

        valid_documents = []
        valid_embeddings = []
        seen_ids=set()
        # Validate and clean documents.
        for doc, embedding in zip(documents, embeddings):

            if not isinstance(doc, dict):
                continue

            content = doc.get("content", "")
            doc_id=doc.get("id", "")

            
            if not  isinstance(doc_id,str) or not doc_id.strip()  :
                continue

            if not isinstance(content, str) or not content.strip():
                continue

            

            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)

            content = content.strip()

            if len(content) < 10:
                continue

            content = " ".join(content.split())

            valid_documents.append({
                "id":doc_id,
                "content": content,
                "metadata": doc.get("metadata", {})
            })

            valid_embeddings.append(embedding.tolist())

        if not valid_documents:
            return {
                "added_count": 0,
                "total_documents": self.collection.count(),
                "message": "No valid content"
            }

        texts = [
            doc["content"] for doc in valid_documents
        ]

        metadatas = [
            doc["metadata"] for doc in valid_documents
        ]
        ids=[
            doc["id"] for doc in valid_documents
        ]

        # Generate unique IDs for every document chunk.
        try:
            self.collection.add(
                ids=ids,
                embeddings=valid_embeddings,
                documents=texts,
                metadatas=metadatas
            )

            return {
                "added_count": len(valid_documents),
                "total_documents": self.collection.count()
            }

        except Exception as e:
            print(f"Error adding documents: {e}")

            return {
                "added_count": 0,
                "total_documents": self.collection.count(),
                "error": str(e)
            }

    def search(self, query_embedding, n_results=5):
        """Find the most similar documents for a query embedding."""

        if self.collection is None:
            raise RuntimeError("Vector store is not initialized.")

        if self.collection.count() == 0:
            return []

        try:
            n_results = min(n_results, self.collection.count())

            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )

            retrieved_documents = []

            for id,doc, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                similarity = 1 - distance

                retrieved_documents.append({
                    "id":id,
                    "content": doc,
                    "metadata": metadata,
                    "relevance": similarity
                })

            return retrieved_documents

        except Exception as e:
            print(f"Vector search error: {e}")
            return []

    def count(self):
        """Return the total number of stored documents."""

        if self.collection is None:
            return 0

        return self.collection.count()

    def close(self):
        if self.client is not None:
            print("Closing ChromaDB client...")
            self.client.close()
            self.client = None
            self.collection = None
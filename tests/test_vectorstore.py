
import tempfile

from app.embeddings.embedder import Embedder
from app.retrieval.vector_store import VectorStore


embedder = Embedder()
embedder.load_model()

documents = [
    {
        "content": "Machine learning allows computers to learn from data.",
        "metadata": {"source": "test.pdf", "page": 1}
    },
    {
        "content": "Deep learning uses neural networks with multiple layers.",
        "metadata": {"source": "test.pdf", "page": 2}
    },
    {
        "content": "Python is widely used for software development.",
        "metadata": {"source": "test.txt", "page": 1}
    }
]

texts = [doc["content"] for doc in documents]
embeddings = embedder.generate_embeddings(texts)

with tempfile.TemporaryDirectory() as temp_dir:

    vector_store = VectorStore(persist_dir=temp_dir)

    try:
        vector_store.initialize()

        result = vector_store.add_documents(
            documents, embeddings
        )

        print("\nAdd documents result:")
        print(result)

        assert result["added_count"] == 3
        assert vector_store.count() == 3

        query = "What is machine learning?"
        query_embedding = embedder.generate_embedding(query)

        results = vector_store.search(
            query_embedding,
            n_results=2
        )

        print("\nSearch results:")

        for doc in results:
            print("\nContent:", doc["content"])
            print("Metadata:", doc["metadata"])
            print("Relevance:", round(doc["relevance"], 4))

        assert len(results) == 2
        assert results[0]["relevance"] >= results[1]["relevance"]

        print("\nVECTOR STORE TEST PASSED!")

    finally:
        # Close ChromaDB before deleting temporary files.
        if vector_store.client is not None:
            vector_store.client.close()


import uuid

from app.embeddings.embedder import Embedder
from app.retrieval.vector_store import VectorStore
from app.retrieval.hybrid_search import HybridSearch
from app.retrieval.reranker import Reranker
from app.retrieval.mmr import MMR


def test_retrieval_pipeline():

    print("\n========== RETRIEVAL PIPELINE TEST ==========")

    # --------------------------------
    # 1. Initialize components
    # --------------------------------

    embedder = Embedder()
    embedder.load_model()

    vector_store = VectorStore()
    vector_store.initialize()

    hybrid_search = HybridSearch(
        vector_store=vector_store,
        embedder=embedder,
        top_k=3,
        dense_k=5,
        sparse_k=5
    )

    reranker = Reranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k=3
    )
    mmr = MMR(
        embedder=embedder,
        lambda_param=0.7,
        top_k=3
    )
    # --------------------------------
    # 2. Prepare sample documents
    # --------------------------------

    documents = [
        {
            "id": f"test_{uuid.uuid4().hex}",
            "content": "Machine learning is a subset of artificial intelligence that enables computers to learn from data.",
            "metadata": {"source": "ml_notes.pdf"}
        },
        {
            "id": f"test_{uuid.uuid4().hex}",
            "content": "Supervised learning uses labeled training data to train machine learning models.",
            "metadata": {"source": "ml_notes.pdf"}
        },
        {
            "id": f"test_{uuid.uuid4().hex}",
            "content": "Deep learning uses neural networks with multiple hidden layers to learn complex patterns.",
            "metadata": {"source": "dl_notes.pdf"}
        },
        {
            "id": f"test_{uuid.uuid4().hex}",
            "content": "Python is a programming language commonly used for software development and automation.",
            "metadata": {"source": "python_notes.pdf"}
        },
        {
            "id": f"test_{uuid.uuid4().hex}",
            "content": "Natural language processing enables computers to understand and process human language.",
            "metadata": {"source": "nlp_notes.pdf"}
        },
        {
            "id": f"test_{uuid.uuid4().hex}",
            "content": "Database management systems organize, store, and retrieve structured information.",
            "metadata": {"source": "db_notes.pdf"}
        }
    ]

    query = "What is machine learning and how do computers learn from data?"

    # --------------------------------
    # 3. Generate embeddings
    # --------------------------------

    print("\n1. Generating embeddings...")

    embeddings = embedder.generate_embeddings(
        [doc["content"] for doc in documents]
    )

    assert len(embeddings) == len(documents)

    print("Embeddings generated:", len(embeddings))

    # --------------------------------
    # 4. Add documents to vector store
    # --------------------------------

    print("\n2. Adding documents to vector store...")
    print("Documents in vector store before insertion:",
      vector_store.count())
    
    result = vector_store.add_documents(documents, embeddings)

    print("Documents in vector store after insertion:",
      vector_store.count())
    
    print("Vector store result:", result)
    print("Total documents in vector store:", vector_store.count())

    # --------------------------------
    # 5. Build BM25 index
    # --------------------------------

    print("\n3. Building BM25 index...")

    hybrid_search.build_bm25_index(documents)

    print("BM25 index built successfully")

    # --------------------------------
    # 6. Dense retrieval
    # --------------------------------

    print("\n4. Testing dense retrieval...")

    dense_results = hybrid_search.dense_search(query)

    print("Dense results:", len(dense_results))
    print("Raw dense results:", dense_results)

    for doc in dense_results:
        print("ID:", doc["id"])
        print("Content:", doc["content"][:100])

    assert len(dense_results) > 0

    # --------------------------------
    # 7. Sparse retrieval
    # --------------------------------

    print("\n5. Testing sparse retrieval...")

    sparse_results = hybrid_search.sparse_search(query)

    print("Sparse results:", len(sparse_results))

    for doc in sparse_results:
        print("ID:", doc["id"])
        print("Content:", doc["content"][:100])

    assert len(sparse_results) > 0

    # --------------------------------
    # 8. Reciprocal Rank Fusion
    # --------------------------------

    print("\n6. Testing Reciprocal Rank Fusion...")

    hybrid_results = hybrid_search.rrf(query)

    print("RRF results:", len(hybrid_results))

    for doc in hybrid_results:
        print("ID:", doc["id"])
        print("RRF Score:", doc["rrf_score"])

    assert len(hybrid_results) > 0

    hybrid_ids = [doc["id"] for doc in hybrid_results]

    assert len(hybrid_ids) == len(set(hybrid_ids))
    assert all("rrf_score" in doc for doc in hybrid_results)

        # --------------------------------
    # 9. Cross-Encoder reranking
    # --------------------------------

    print("\n7. Testing Cross-Encoder reranking...")

    reranker_results = reranker.rerank(query, hybrid_results)

    print("\nCross-Encoder Results:")
    for i, doc in enumerate(reranker_results, 1):
        print(f"\nRank: {i}")
        print(f"ID: {doc['id']}")
        print(f"Content: {doc['content'][:200]}...")
        print(f"RRF Score: {doc['rrf_score']:.4f}")
        print(f"Rerank Score: {doc['rerank_score']:.4f}")

    # --------------------------------
    # 10. MMR selection
    # --------------------------------

    print("\n8. Testing MMR selection...")

    final_results = mmr.select_documents(query, reranker_results)

    print("\n========== FINAL RETRIEVED DOCUMENTS ==========")

    for i, doc in enumerate(final_results, 1):
        print(f"\nFinal Rank: {i}")
        print(f"ID: {doc['id']}")
        print(f"Content: {doc['content'][:200]}...")
        print(f"RRF Score: {doc['rrf_score']:.4f}")
        print(f"Cross-Encoder Score: {doc['rerank_score']:.4f}")

    # --------------------------------
    # 11. Final assertions
    # --------------------------------

    assert len(final_results) > 0
    assert len(final_results) <= mmr.top_k

    final_ids = [doc["id"] for doc in final_results]

    assert len(final_ids) == len(set(final_ids))

    assert all(
        "id" in doc
        and "content" in doc
        and "metadata" in doc
        and "rrf_score" in doc
        and "rerank_score" in doc
        for doc in final_results
    )

    print("\n========== RETRIEVAL PIPELINE PASSED ==========")
if __name__ == "__main__":
    test_retrieval_pipeline()

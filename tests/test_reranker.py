
from app.retrieval.reranker import Reranker


def test_reranker():

    print("\n========== RERANKER TEST ==========")

    # 1. Initialize reranker
    reranker = Reranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k=3
    )

    # 2. Sample query
    query = "What is machine learning?"

    # 3. Sample documents
    documents = [
        {
            "id": "doc_1",
            "content": "Machine learning is a subset of artificial intelligence.",
            "metadata": {"source": "lecture1.pdf"},
            "rrf_score": 0.032
        },
        {
            "id": "doc_2",
            "content": "Python is a popular programming language.",
            "metadata": {"source": "lecture2.pdf"},
            "rrf_score": 0.025
        },
        {
            "id": "doc_3",
            "content": "Machine learning algorithms learn patterns from data.",
            "metadata": {"source": "lecture3.pdf"},
            "rrf_score": 0.030
        },
        {
            "id": "doc_4",
            "content": "Deep learning uses neural networks with multiple layers.",
            "metadata": {"source": "lecture4.pdf"},
            "rrf_score": 0.028
        }
    ]

    # 4. Run reranking
    results = reranker.rerank(query, documents)

    # 5. Display results
    print("\nQuery:", query)
    print("\nReranked Documents:")

    for rank, doc in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print("ID:", doc["id"])
        print("Content:", doc["content"])
        print("RRF Score:", doc["rrf_score"])
        print("Rerank Score:", doc["rerank_score"])

    # 6. Basic assertions
    assert len(results) <= reranker.top_k
    assert all("rerank_score" in doc for doc in results)

    rerank_scores = [doc["rerank_score"] for doc in results]
    assert rerank_scores == sorted(rerank_scores, reverse=True)

    # Original documents should remain unchanged
    assert all("rerank_score" not in doc for doc in documents)

    print("\nRERANKER TEST PASSED!")


if __name__ == "__main__":
    test_reranker()

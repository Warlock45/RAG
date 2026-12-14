
from app.embeddings.embedder import Embedder
from app.retrieval.mmr import MMR


def test_mmr():

    print("\n========== MMR TEST ==========")

    # 1. Initialize Embedder
    embedder = Embedder()
    embedder.load_model()

    # 2. Initialize MMR
    mmr = MMR(
        embedder=embedder,
        lambda_param=0.7,
        top_k=3
    )

    # 3. Prepare sample documents
    documents = [
        {
            "id": "doc_1",
            "content": "Machine learning enables computers to learn patterns from data.",
            "metadata": {"source": "ml.pdf"},
            "rrf_score": 0.032,
            "rerank_score": 8.5
        },
        {
            "id": "doc_2",
            "content": "Machine learning algorithms identify patterns and relationships in datasets.",
            "metadata": {"source": "ml.pdf"},
            "rrf_score": 0.030,
            "rerank_score": 8.2
        },
        {
            "id": "doc_3",
            "content": "Supervised learning trains models using labeled training examples.",
            "metadata": {"source": "ml.pdf"},
            "rrf_score": 0.028,
            "rerank_score": 7.9
        },
        {
            "id": "doc_4",
            "content": "Deep learning uses neural networks with multiple hidden layers.",
            "metadata": {"source": "dl.pdf"},
            "rrf_score": 0.026,
            "rerank_score": 7.5
        },
        {
            "id": "doc_5",
            "content": "Python is a programming language used for software development.",
            "metadata": {"source": "python.pdf"},
            "rrf_score": 0.024,
            "rerank_score": 5.0
        }
    ]

    query = "How does machine learning learn patterns from data?"

    # --------------------------------
    # TEST 1: Normal MMR selection
    # --------------------------------

    print("\n1. Testing normal MMR selection...")

    results = mmr.select_documents(query, documents)

    for rank, doc in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print("ID:", doc["id"])
        print("Content:", doc["content"])
        print("RRF Score:", doc["rrf_score"])
        print("Rerank Score:", doc["rerank_score"])

    assert len(results) == 3
    assert all(isinstance(doc, dict) for doc in results)

    print("Normal selection passed!")

    # --------------------------------
    # TEST 2: No duplicate documents
    # --------------------------------

    print("\n2. Testing duplicate prevention...")

    result_ids = [doc["id"] for doc in results]

    assert len(result_ids) == len(set(result_ids))

    print("Duplicate prevention passed!")

    # --------------------------------
    # TEST 3: Empty documents
    # --------------------------------

    print("\n3. Testing empty documents...")

    results = mmr.select_documents(query, [])

    assert results == []

    print("Empty documents test passed!")

    # --------------------------------
    # TEST 4: top_k greater than documents
    # --------------------------------

    print("\n4. Testing top_k greater than document count...")

    mmr_large = MMR(
        embedder=embedder,
        lambda_param=0.7,
        top_k=10
    )

    results = mmr_large.select_documents(query, documents[:2])

    assert len(results) == 2

    print("top_k edge case passed!")

    # --------------------------------
    # TEST 5: Invalid query
    # --------------------------------

    print("\n5. Testing invalid query...")

    try:
        mmr.select_documents("", documents)
        assert False, "Expected ValueError for empty query"
    except ValueError:
        print("Invalid query test passed!")

    # --------------------------------
    # TEST 6: Invalid document format
    # --------------------------------

    print("\n6. Testing invalid documents...")

    invalid_documents = [
        {
            "id": "doc_invalid",
            "content": 123,
            "metadata": {}
        }
    ]

    try:
        mmr.select_documents(query, invalid_documents)
        assert False, "Expected ValueError for invalid document"
    except ValueError:
        print("Invalid document test passed!")

    # --------------------------------
    # TEST 7: Similarity calculation
    # --------------------------------

    print("\n7. Testing cosine similarity...")

    similarity = mmr.calculate_similarity(
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0]
    )

    assert abs(similarity - 1.0) < 1e-6

    zero_similarity = mmr.calculate_similarity(
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0]
    )

    assert zero_similarity == 0.0

    print("Cosine similarity tests passed!")

    print("\n========== MMR TEST PASSED ==========")


if __name__ == "__main__":
    test_mmr()

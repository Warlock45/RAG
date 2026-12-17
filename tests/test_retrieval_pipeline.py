
import tempfile
from pathlib import Path

from app.embeddings.embedder import Embedder
from app.retrieval.vector_store import VectorStore
from app.retrieval.hybrid_search import HybridSearch
from app.retrieval.reranker import Reranker
from app.retrieval.mmr import MMR


def expect_exception(exception, function, *args, **kwargs):
    """Verify that a function raises the expected exception."""
    try:
        function(*args, **kwargs)
    except exception:
        return
    except Exception as e:
        raise AssertionError(
            f"Expected {exception.__name__}, got {type(e).__name__}: {e}"
        )
    raise AssertionError(f"Expected {exception.__name__}, but no exception was raised.")


def create_documents():
    """Create a deterministic test dataset."""

    return [
        {
            "id": "doc_001",
            "content": "Machine learning enables computers to learn patterns from data.",
            "metadata": {"source": "ml_notes.txt"}
        },
        {
            "id": "doc_002",
            "content": "Supervised learning trains models using labeled training datasets.",
            "metadata": {"source": "ml_notes.txt"}
        },
        {
            "id": "doc_003",
            "content": "Unsupervised learning discovers hidden patterns in unlabeled data.",
            "metadata": {"source": "ml_notes.txt"}
        },
        {
            "id": "doc_004",
            "content": "Deep learning uses neural networks with multiple hidden layers.",
            "metadata": {"source": "dl_notes.txt"}
        },
        {
            "id": "doc_005",
            "content": "Natural language processing helps computers understand human language.",
            "metadata": {"source": "nlp_notes.txt"}
        },
        {
            "id": "doc_006",
            "content": "Python is commonly used for automation and software development.",
            "metadata": {"source": "python_notes.txt"}
        },
        {
            "id": "doc_007",
            "content": "Relational databases organize information using tables and relationships.",
            "metadata": {"source": "db_notes.txt"}
        },
        {
            "id": "doc_008",
            "content": "Reinforcement learning trains agents through rewards and penalties.",
            "metadata": {"source": "rl_notes.txt"}
        }
    ]


def main():

    print("\n========== RETRIEVAL PIPELINE TEST ==========\n")

    temp_dir = tempfile.TemporaryDirectory()
    vector_store = None

    try:
        # ------------------------------------------------
        # 1. INITIALIZATION
        # ------------------------------------------------

        print("1. Initializing components...")

        embedder = Embedder()
        embedder.load_model()

        vector_store = VectorStore(
            persist_dir=str(Path(temp_dir.name) / "chroma_db")
        )
        vector_store.initialize()

        hybrid = HybridSearch(
            vector_store=vector_store,
            embedder=embedder,
            rrf_k=60,
            top_k=6,
            dense_k=8,
            sparse_k=8
        )

        reranker = Reranker(top_k=5)

        mmr = MMR(
            embedder=embedder,
            lambda_param=0.7,
            top_k=3
        )

        print("Initialization successful.")

        # ------------------------------------------------
        # 2. DATA AND EMBEDDINGS
        # ------------------------------------------------

        print("\n2. Preparing documents...")

        documents = create_documents()

        ids = [doc["id"] for doc in documents]

        assert len(ids) == len(set(ids)), "Duplicate document IDs found."
        assert len(documents) == 8

        texts = [doc["content"] for doc in documents]
        embeddings = embedder.generate_embeddings(texts)

        assert len(embeddings) == len(documents)

        print("Document preparation successful.")

        # ------------------------------------------------
        # 3. VECTOR STORE TESTS
        # ------------------------------------------------

        print("\n3. Testing vector store...")

        result = vector_store.add_documents(documents, embeddings)

        assert result["upserted_count"] == len(documents)
        assert result["total_documents"] == len(documents)

        initial_count = vector_store.collection.count()

        # Reinsert identical documents with identical IDs.
        duplicate_result = vector_store.add_documents(
            documents, embeddings
        )

        assert duplicate_result["total_documents"] == initial_count
        assert vector_store.collection.count() == initial_count

        print("Repeated upsert does not increase collection count.")

        # Empty input.
        empty_result = vector_store.add_documents([], [])

        assert empty_result["total_documents"] == initial_count

        # Mismatched input lengths.
        expect_exception(
            ValueError,
            vector_store.add_documents,
            documents,
            embeddings[:2]
        )

        print("Vector store edge cases passed.")

        # ------------------------------------------------
        # 4. DENSE RETRIEVAL
        # ------------------------------------------------

        print("\n4. Testing dense retrieval...")

        query = "How does supervised machine learning work?"

        dense_results = hybrid.dense_search(query)

        assert len(dense_results) > 0
        assert len(dense_results) <= hybrid.dense_k

        dense_ids = [doc["id"] for doc in dense_results]

        assert len(dense_ids) == len(set(dense_ids))

        for doc in dense_results:
            assert "content" in doc
            assert "metadata" in doc
            assert "relevance" in doc

        expect_exception(
            ValueError,
            hybrid.dense_search,
            ""
        )

        print(f"Dense retrieval returned {len(dense_results)} documents.")

        # ------------------------------------------------
        # 5. SPARSE RETRIEVAL
        # ------------------------------------------------

        print("\n5. Testing sparse retrieval...")

        hybrid.build_bm25_index(documents)

        sparse_results = hybrid.sparse_search(
            "supervised learning labeled datasets"
        )

        assert len(sparse_results) > 0
        assert len(sparse_results) <= hybrid.sparse_k

        sparse_ids = [doc["id"] for doc in sparse_results]

        assert len(sparse_ids) == len(set(sparse_ids))

        # Query with words absent from the corpus.
        no_match_results = hybrid.sparse_search(
            "quantum cryptography blockchain"
        )

        assert no_match_results == []

        expect_exception(
            ValueError,
            hybrid.sparse_search,
            ""
        )

        expect_exception(
            ValueError,
            hybrid.build_bm25_index,
            []
        )

        print("Sparse retrieval edge cases passed.")

        # ------------------------------------------------
        # 6. RECIPROCAL RANK FUSION
        # ------------------------------------------------

        print("\n6. Testing Reciprocal Rank Fusion...")

        fused_results = hybrid.rrf(query)

        assert len(fused_results) > 0
        assert len(fused_results) <= hybrid.top_k

        fused_ids = [doc["id"] for doc in fused_results]

        # Same document must not appear twice after fusion.
        assert len(fused_ids) == len(set(fused_ids))

        for doc in fused_results:
            assert "rrf_score" in doc
            assert isinstance(doc["rrf_score"], float)
            assert doc["rrf_score"] > 0

        assert fused_results == sorted(
            fused_results,
            key=lambda doc: doc["rrf_score"],
            reverse=True
        )

        expect_exception(
            ValueError,
            hybrid.rrf,
            ""
        )

        print(f"RRF returned {len(fused_results)} unique documents.")

        # ------------------------------------------------
        # 7. CROSS-ENCODER RERANKING
        # ------------------------------------------------

        print("\n7. Testing Cross-Encoder reranking...")

        reranked_results = reranker.rerank(
            query,
            fused_results
        )

        assert len(reranked_results) > 0
        assert len(reranked_results) <= reranker.top_k

        reranked_ids = [doc["id"] for doc in reranked_results]

        assert len(reranked_ids) == len(set(reranked_ids))

        for doc in reranked_results:
            assert "rerank_score" in doc
            assert isinstance(doc["rerank_score"], float)

        assert reranked_results == sorted(
            reranked_results,
            key=lambda doc: doc["rerank_score"],
            reverse=True
        )

        # Empty documents.
        assert reranker.rerank(query, []) == []

        expect_exception(
            ValueError,
            reranker.rerank,
            "",
            fused_results
        )

        expect_exception(
            ValueError,
            reranker.rerank,
            query,
            "invalid documents"
        )

        print("Cross-Encoder edge cases passed.")

        # ------------------------------------------------
        # 8. MAXIMUM MARGINAL RELEVANCE
        # ------------------------------------------------

        print("\n8. Testing MMR selection...")

        final_results = mmr.select_documents(
            query,
            reranked_results
        )

        assert len(final_results) > 0
        assert len(final_results) <= mmr.top_k

        final_ids = [doc["id"] for doc in final_results]

        assert len(final_ids) == len(set(final_ids))

        # MMR should preserve previous ranking information.
        for doc in final_results:
            assert "content" in doc
            assert "rerank_score" in doc
            assert "rrf_score" in doc

        # Empty input.
        assert mmr.select_documents(query, []) == []

        expect_exception(
            ValueError,
            mmr.select_documents,
            "",
            reranked_results
        )

        expect_exception(
            ValueError,
            mmr.select_documents,
            query,
            "invalid documents"
        )

        # Similarity with zero vectors should not crash.
        import numpy as np

        zero_similarity = mmr.calculate_similarity(
            np.zeros(384),
            np.ones(384)
        )

        assert zero_similarity == 0.0

        print("MMR edge cases passed.")

        # ------------------------------------------------
        # 9. FINAL PIPELINE VALIDATION
        # ------------------------------------------------

        print("\n9. Final pipeline validation...")

        assert len(final_results) == min(
            mmr.top_k,
            len(reranked_results)
        )

        print("\n========== FINAL RESULTS ==========\n")

        for rank, doc in enumerate(final_results, 1):
            print(f"Rank: {rank}")
            print(f"ID: {doc['id']}")
            print(f"Content: {doc['content']}")
            print(f"RRF Score: {doc['rrf_score']:.4f}")
            print(f"Rerank Score: {doc['rerank_score']:.4f}")
            print("-" * 50)

        print("\n========== ALL RETRIEVAL TESTS PASSED ==========")

    finally:
        if vector_store is not None:
            vector_store.close()

        temp_dir.cleanup()


if __name__ == "__main__":
    main()

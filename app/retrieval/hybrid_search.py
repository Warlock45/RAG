from rank_bm25 import BM25Okapi

from typing import List, Dict, Any, Optional

from app.retrieval.vector_store import VectorStore


class HybridSearch:
    """uses semantic search and rank_bm25 keyword search and the integrate it using rrf """
    def __init__(self,
                 vector_store:VectorStore,
                 embedder,
                 rrf_k:int=60,
                 top_k:int=5,
                 dense_k:int=10,
                 sparse_k:int=10
                ):
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        if not isinstance(dense_k, int) or isinstance(dense_k, bool) or dense_k<= 0:
            raise ValueError("dense_k must be a positive integer")

        if not isinstance(sparse_k, int) or isinstance(sparse_k, bool) or sparse_k <= 0:
            raise ValueError("sparse_k must be a positive integer")

        self.vector_store=vector_store
        self.rrf_k=rrf_k
        self.embedder=embedder
        self.top_k=top_k
        self.dense_k=dense_k
        self.sparse_k=sparse_k
        self.bm25=None
        self.documents=[]



    def build_bm25_index(self,documents):
        valid_documents=[]
        tokenized_doc=[]

        if not isinstance(documents,list) :
             raise ValueError("Incorrect format of documents")

        for doc in documents:
            if not isinstance(doc,dict) or "content" not in doc or not isinstance(doc["content"],str)  :
                 raise ValueError("Incorrect format of documents")
            if  "id" not in doc or not isinstance(doc["id"],str) or not doc["id"].strip()  :
                 raise ValueError("Invalid id format")

            if not doc["content"].strip():
                continue
            token_text=doc["content"].lower().split()
            if token_text:
                 valid_documents.append(doc)
                 tokenized_doc.append(token_text)

        if not valid_documents:
             raise ValueError("Document is empty")

        self.documents=valid_documents
        self.bm25=BM25Okapi(tokenized_doc)

    def sparse_search(self,query):
        if self.bm25 is None:
            raise RuntimeError("BM25 index has not been built")
        if not isinstance(query,str) or not query.strip():
            raise ValueError("Invald Query")
        tokenized_query=query.lower().split()
        scores=self.bm25.get_scores(tokenized_query)
        indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )
        top_indices = [
            i for i in indices
            if scores[i] > 0
        ][:self.sparse_k]
        found_docs=[self.documents[i] for i in top_indices]
        return found_docs

    def dense_search(self,query):
        if not isinstance(query,str) or not query.strip():
            raise ValueError("Invald Query")

        query_embedding=self.embedder.generate_embedding(query)
        return self.vector_store.search(query_embedding, n_results=self.dense_k)

    def rrf(self,query):
        if not isinstance(query,str) or not query.strip():
            raise ValueError("Invald Query")

        sparse_docs=self.sparse_search(query)
        dense_docs=self.dense_search(query)

        rrf_scores={}
        documents_by_id={}

        for i,doc in enumerate(sparse_docs,1):
            doc_id=doc["id"]
            rrf_scores[doc_id]= rrf_scores.get(doc_id,0)+1/(self.rrf_k+i)
            documents_by_id[doc_id]=doc
        for i,doc in enumerate(dense_docs,1):
            doc_id=doc["id"]
            rrf_scores[doc_id]=rrf_scores.get(doc_id,0)+1/(self.rrf_k+i)
            documents_by_id[doc_id]=doc
        sorted_ids = sorted(
            rrf_scores,
            key=lambda doc_id: rrf_scores[doc_id],
            reverse=True
        )


        ranked_doc = [
            {
                **documents_by_id[doc_id],
                "rrf_score": rrf_scores[doc_id]
            }
            for doc_id in sorted_ids
        ]
        return ranked_doc[:self.top_k]

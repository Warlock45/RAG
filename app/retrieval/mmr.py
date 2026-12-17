import numpy as np
from typing import List, Dict, Any

class MMR:
    def __init__(self,embedder, lambda_param:float=0.7, top_k:int =3):
        if not isinstance(top_k,int) or isinstance(top_k,bool) or top_k<=0:
            raise ValueError("top_k must be a positive integer")
        if (
            not isinstance(lambda_param, (int, float))
            or isinstance(lambda_param, bool)
            or not 0 <= lambda_param <= 1
        ):
            raise ValueError("lambda_param must be between 0 and 1")
        self.embedder=embedder
        self.lambda_param=float(lambda_param)
        self.top_k=top_k

    def calculate_similarity(self, embedding1, embedding2):

        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)

        return float(similarity)

    def select_documents(self,query,documents):

        if not isinstance(query,str) or not query.strip():
            raise ValueError("Invald Query")

        if not isinstance(documents,list) :
            raise ValueError("Incorrect format of documents")

        if not documents:
            return []

        for doc in documents:
            if not isinstance(doc,dict) or "content" not in doc or not isinstance(doc["content"],str)  :
                raise ValueError("Incorrect format of documents")

        query_embedding=self.embedder.generate_embedding(query)
        document_embeddings=self.embedder.generate_embeddings([doc["content"] for doc in documents])

        selected=[]
        remaining_indices=list(range(len(documents)))

        relevance=[]
        for doc_embedding in document_embeddings:
            relevance.append(self.calculate_similarity(query_embedding,doc_embedding))

        first_index = max(
            remaining_indices,
            key=lambda i: relevance[i]
        )
        selected.append(first_index)
        remaining_indices.remove(first_index)

        while remaining_indices and len(selected)<self.top_k:
            best_score = float("-inf")
            best_index = -1
            for candiate_index in remaining_indices:
                # Find maximum similarity with already selected documents
                max_similarity=max(
                    self.calculate_similarity(document_embeddings[candiate_index],document_embeddings[selected_index])
                    for selected_index in selected
                )
                # Calculate MMR score
                mmr_score=self.lambda_param*relevance[candiate_index]-(1-self.lambda_param)*max_similarity
                # Track the best candidate
                if mmr_score>best_score:
                    best_index=candiate_index
                    best_score=mmr_score

            # Add the best candidate to selected documents
            selected.append(best_index)
            remaining_indices.remove(best_index)

        return [documents[i] for i in selected]

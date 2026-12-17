
from sentence_transformers import CrossEncoder

class Reranker():
    def __init__(self,model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",top_k=5):
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        self.model_name=model_name
        self.model=None
        self.top_k=top_k

    def load_model(self):

        """Loading the cross-encoder model"""
        if self.model is not None:
            return
        try:
            print(f"Loading cross-encoder model: {self.model_name}")
            self.model=CrossEncoder(self.model_name)
            print("Cross-encoder model loaded successfully")

        except Exception as e:
            print(f"Failed to load the Cross-Encode model: {e}")
            raise

    def rerank(self,query,documents):
        if self.model is None:
            self.load_model()
        if not isinstance(query,str) or not query.strip():
            raise ValueError("Incorrect format of query")

        if not isinstance(documents,list) :
            raise ValueError("Incorrect format of documents")
        if not documents:
            return []
        pairs=[]
        for doc in documents:
            if not isinstance(doc,dict) or "content" not in doc or not isinstance(doc["content"],str)  :
                raise ValueError("Incorrect format of documents")
            pairs.append((query,doc["content"]))

        scores=self.model.predict(pairs)

        ranked_input = []

        for doc, score in zip(documents, scores):
            updated_doc = {
                **doc,
                "rerank_score": float(score)
            }
            ranked_input.append(updated_doc)
        ranked_input=sorted(
            ranked_input,
            key=lambda doc : doc["rerank_score"],
            reverse=True
        )
        return ranked_input[:self.top_k]

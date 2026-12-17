
from sentence_transformers import SentenceTransformer


class Embedder:
    """Generate text embeddings using Sentence Transformers."""

    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None

    def load_model(self):
        """Load the embedding model."""
        if self.model is not None:
            return
        try:
            print(f"Loading embedding model: {self.model_name}")

            self.model = SentenceTransformer(self.model_name)

            print("Embedding model loaded successfully!")

        except Exception as e:
            print(f"Failed to load embedding model: {e}")
            raise

    def generate_embeddings(self, texts):
        """Generate embeddings for multiple text chunks."""

        if self.model is None:
            raise RuntimeError("Embedding model is not loaded.")

        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            show_progress_bar=False,
            batch_size=8,
            convert_to_numpy=True
        )

        return embeddings

    def generate_embedding(self, text):
        """Generate embedding for a single text."""

        return self.generate_embeddings([text])[0]

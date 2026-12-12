
from app.embeddings.embedder import Embedder

# Initialize embedder
embedder = Embedder()

# Load model
embedder.load_model()

# Test single text
text = "Machine learning is a branch of artificial intelligence."

embedding = embedder.generate_embedding(text)

print("\nSingle text embedding:")
print("Shape:", embedding.shape)
print("First 5 values:", embedding[:5])

# Test multiple texts
texts = [
    "Machine learning uses data to learn patterns.",
    "Deep learning uses neural networks.",
    "Python is a programming language."
]

embeddings = embedder.generate_embeddings(texts)

print("\nMultiple text embeddings:")
print("Shape:", embeddings.shape)

assert embedding.shape == (384,)
assert embeddings.shape == (3, 384)

print("\nEMBEDDING TEST PASSED!")

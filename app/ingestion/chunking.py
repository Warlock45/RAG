def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200
):
    if chunk_size <= overlap or overlap < 0:
        raise ValueError("chunk_size must be greater than overlap")

    if not text or not text.strip():
        return []

    words = text.split()

    if len(words) <= chunk_size:
        return [text]

    chunks = []

    step = chunk_size - overlap

    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])

        if chunk.strip():
            chunks.append(chunk)

    return chunks
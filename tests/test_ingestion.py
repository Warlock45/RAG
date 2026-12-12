
import sys
from pathlib import Path

from app.ingestion.document_loader import (
    PDFContentExtractor,
    TextProcessor
)


def test_pdf_ingestion(pdf_path):
    print("\n========== PDF INGESTION TEST ==========")

    extractor = PDFContentExtractor(pdf_path)

    # Step 1: Extract text from PDF
    result = extractor.extract_all()

    print("\n1. PDF Extraction")
    print("Total pages:", result["total_pages"])

    # Step 2: Convert extracted pages into documents/chunks
    documents = extractor.create_documents()

    print("\n2. PDF Chunking")
    print("Total chunks:", len(documents))

    assert len(documents) > 0, "No documents were created!"

    # Step 3: Check metadata and content
    for i, doc in enumerate(documents[:5], start=1):
        print(f"\nChunk {i}:")
        print("Content:", doc["content"][:150])
        print("Metadata:", doc["metadata"])

        assert doc["content"].strip(), "Empty chunk found!"
        assert "source" in doc["metadata"]
        assert "page" in doc["metadata"]
        assert "chunk" in doc["metadata"]

    print("\nPDF INGESTION PASSED!")


def test_text_ingestion():
    print("\n========== TEXT INGESTION TEST ==========")

    sample_text = """
    Machine learning is a branch of artificial intelligence.
    It allows computers to learn from data.

    Deep learning uses neural networks.
    It is used in computer vision and NLP.
    """

    documents = TextProcessor.process_text_content(
        sample_text,
        source_name="test_document.txt",
        chunk_size=10,
        overlap=2
    )

    print("\nTotal chunks:", len(documents))

    assert len(documents) > 0, "No text chunks created!"

    for i, doc in enumerate(documents, start=1):
        print(f"\nChunk {i}:")
        print("Content:", doc["content"])
        print("Metadata:", doc["metadata"])

    print("\nTEXT INGESTION PASSED!")


if __name__ == "__main__":

    test_text_ingestion()

    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]

        if not Path(pdf_path).is_file():
            print("PDF file not found:", pdf_path)
            sys.exit(1)

        test_pdf_ingestion(pdf_path)
    else:
        print("\nNo PDF supplied. Skipping PDF test.")

    print("\n========== ALL REQUESTED TESTS COMPLETED ==========")

from baseline.loader import load_pdf
from baseline.chunker import chunk_documents
from baseline.indexer import index_documents


def ingest_pdf(file_path: str):
    documents = load_pdf(file_path)
    print(f"Pages loaded: {len(documents)}")

    chunks = chunk_documents(documents)
    print(f"Chunks created: {len(chunks)}")

    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i + 1}")
        print(f"Length: {len(chunk.page_content)}")
        print(f"Metadata: {chunk.metadata}")
        print(chunk.page_content[:200])

    index_documents(chunks)
    print("\nIndexing completed successfully")


if __name__ == "__main__":
    ingest_pdf("documents/master_service_agreement.pdf")

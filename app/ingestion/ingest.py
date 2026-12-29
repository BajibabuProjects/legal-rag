from app.ingestion.docling_loader import load_document
from app.ingestion.structure_chunker import chunk_document
from app.ingestion.indexer import index_documents
from time import perf_counter


def ingest_pdf(file_path: str):
    start = perf_counter()
    document = load_document(file_path)
    chunks = chunk_document(document, file_path)
    print("Total chunks:", len(chunks))
    index_documents(chunks)
    print("Indexing completed successfully")
    print("Ingestion time:", round(perf_counter() - start, 2), "seconds")


if __name__ == "__main__":

    ingest_pdf("documents/master_service_agreement.pdf")

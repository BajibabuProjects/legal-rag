from pathlib import Path

from langchain_core.documents import Document
from app.ingestion.docling_loader import load_document


def chunk_document(document, file_path: str):
    chunks = []
    current_heading = ""
    current_content = []
    current_pages = set()

    def save_chunk():
        if not current_content:
            return

        content = "\n".join(current_content)
        chunk = Document(
            page_content=f"{current_heading}\n{content}",
            metadata={
                "source": Path(file_path).name,
                "section": current_heading,
                "pages": sorted(current_pages),
                "chunk_id": len(chunks) + 1,
            },
        )

        chunks.append(chunk)

    for item, level in document.iterate_items():
        label = item.label.value
        text = getattr(item, "text", "").strip()

        pages = {prov.page_no for prov in getattr(item, "prov", [])}

        if label == "section_header":
            save_chunk()
            current_heading = text
            current_content = []
            current_pages = set(pages)
        elif label in ("text", "paragraph", "list_item"):
            if text:
                current_content.append(text)
                current_pages.update(pages)

    # Save the last section
    save_chunk()

    return chunks


if __name__ == "__main__":

    file_path = "documents/master service agreement.pdf"

    document = load_document(file_path)

    chunks = chunk_document(document, file_path)

    print("Total chunks:", len(chunks))

    for chunk in chunks:

        print("\n-------------------------")
        print("Metadata:", chunk.metadata)
        print("Content:", chunk.page_content)
        print("Length:", len(chunk.page_content))

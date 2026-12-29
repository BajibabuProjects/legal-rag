from app.ingestion.docling_loader import load_document

if __name__ == "__main__":
    document = load_document("documents/master service agreement.pdf")
    print("Total pages:", len(document.pages))

    for item, level in document.iterate_items():
        print("\n-------------------------")
        print("Label:", item.label)
        print("Level:", level)
        print("Text:", getattr(item, "text", ""))

        for prov in getattr(item, "prov", []):
            print("Page:", prov.page_no)
            print("Bounding Box:", prov.bbox)

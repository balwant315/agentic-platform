import os
from pypdf import PdfReader
from app.document_store import chunk_text, embed_batch
from app.vector_db import (
    insert_document,
    insert_chunk,
    document_exists,
    delete_document
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, "data")


def extract_text_from_pdf(path):
    reader = PdfReader(path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


def run_ingestion(force: bool = False, uploaded_by: str = None):

    print("\n===============================", flush=True)
    print("Starting ingestion...", flush=True)
    print("Scanning folder:", DATA_FOLDER, flush=True)
    print("===============================\n", flush=True)

    if not os.path.exists(DATA_FOLDER):
        print("Data folder does not exist.", flush=True)
        return

    files = os.listdir(DATA_FOLDER)

    if not files:
        print("No files found in data folder.", flush=True)
        return

    for filename in files:

        if not filename.lower().endswith(".pdf"):
            continue

        file_path = os.path.join(DATA_FOLDER, filename)
        doc_id = filename.replace(".pdf", "")

        print(f"\nProcessing document: {doc_id}", flush=True)

        # Check if document already exists
        if document_exists(doc_id):

            if not force:
                print("Already ingested. Skipping.", flush=True)
                continue

            print("Force enabled — deleting existing document.", flush=True)

            try:
                delete_document(doc_id)
            except Exception as e:
                print(f"Failed to delete existing document: {e}", flush=True)
                continue

        # Extract text
        try:
            print("Extracting text from PDF...", flush=True)
            content = extract_text_from_pdf(file_path)
        except Exception as e:
            print(f"Failed to extract {filename}: {e}", flush=True)
            continue

        if not content.strip():
            print("No extractable text. Skipping.", flush=True)
            continue

        # Insert document metadata
        try:
            insert_document(doc_id, doc_id, "local_source", created_by=uploaded_by)
        except Exception as e:
            print(f"Failed to insert document metadata: {e}", flush=True)
            continue

        # Chunk text
        print("Chunking document...", flush=True)

        try:
            chunks = chunk_text(content, chunk_size=100)
        except Exception as e:
            print(f"Chunking failed: {e}", flush=True)
            continue

        if not chunks:
            print("No chunks created. Skipping.", flush=True)
            continue

        print(f"Total chunks created: {len(chunks)}", flush=True)

        # Generate embeddings
        try:
            print("Generating embeddings...", flush=True)
            embeddings = embed_batch(chunks)
            print("Embeddings generated.", flush=True)
        except Exception as e:
            print(f"Embedding failed for {doc_id}: {e}", flush=True)
            continue

        # Insert chunks
        print("Inserting chunks into vector database...", flush=True)

        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_id = f"{doc_id}_chunk_{idx}"

            try:
                insert_chunk(chunk_id, doc_id, chunk, embedding, created_by=uploaded_by)
            except Exception as e:
                print(f"Failed inserting chunk {idx}: {e}", flush=True)

        print(f"Finished processing document: {doc_id}", flush=True)

    print("\n===============================", flush=True)
    print("Ingestion complete.", flush=True)
    print("===============================\n", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest already processed documents"
    )

    args = parser.parse_args()

    run_ingestion(force=args.force)
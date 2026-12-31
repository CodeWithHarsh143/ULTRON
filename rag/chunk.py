from rag.loader import load_documents
from config import settings
import json
import os
from rag.embedding import add_embedding


def chunk_document(document: dict) -> list[dict]:
    chunks: list[dict] = []
    chunk_id: int = 0
    for part in document["text"].split("\n\n"):  # split by paragraph
        part = part.strip()
        chunks.append(
            {
                "source": document["source"],
                "chunk_id": chunk_id,
                "text": part,
            }
        )

        chunk_id += 1

    return chunks


def create_chunks() -> list[dict]:
    documents: list[dict] = load_documents(settings.KB_FOLDER)
    chunks: list[dict] = []

    for document in documents:
        chunks.extend(chunk_document(document))

    return chunks


def save_vector_store(chunks) -> None:
    with open(settings.VECTOR_STORE_FILE, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4)


def load_vector_store() -> list[dict]:
    with open(settings.VECTOR_STORE_FILE, "r") as file:
        return json.load(file)


def load_chunks():
    if os.path.exists(settings.VECTOR_STORE_FILE):
        chunks = load_vector_store()  # load from store
        print(f"Loaded {len(chunks)} chunks from the {settings.VECTOR_STORE_FILE}")
    else:
        chunks = create_chunks()
        chunks = add_embedding(chunks, settings.EMBED_MODEL)
        save_vector_store(chunks)  # save to store
        print(
            f"Created and embedded {len(chunks)} chunks and saved to {settings.VECTOR_STORE_FILE}"
        )

    return chunks

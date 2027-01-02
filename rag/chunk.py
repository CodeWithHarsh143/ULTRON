from rag.loader import load_documents
from config import settings
from schemas.rag import DocumentContent
from utils.console import warning, info, success
from rag.vector_db import collection
from chromadb.api.models.Collection import Collection


class Chunks:
    @staticmethod
    def delete_old_chunks_version(
        collecion: Collection, document: DocumentContent, old_hash: str
    ):
        collection.delete(
            where={
                "$and": [
                    {"document_id": document.document_id},
                    {"document_hash": old_hash},
                ]
            }
        )

        success("Old document version deleted.")

    @staticmethod
    def chunk_document(document: DocumentContent, collection: Collection):
        # 1. Get existing chunks
        existing = collection.get(
            where={"document_id": document.document_id}, include=["metadatas"]
        )

        old_hash: str = ""

        if existing["ids"]:
            old_hash = existing["metadatas"][0]["document_hash"]

            if old_hash == document.document_hash:
                info("Document unchanged. Skip ingestion.")
                return

            info("Document changed. Creating new version...")

        # 2. Generate new chunks
        ids: list[str] = []
        chunks: list[str] = []
        metadatas: list[dict] = []

        for chunk_idx, part in enumerate(document.text.split("\n\n")):
            part = part.strip()

            if not part:
                continue

            # Include hash in chunk ID (for uniqueness from old chunks)
            chunk_id = f"{document.document_id}_{document.document_hash}_{chunk_idx}"

            ids.append(chunk_id)
            chunks.append(part)

            metadatas.append(
                {
                    "source": document.source,
                    "document_id": document.document_id,
                    "document_hash": document.document_hash,
                    "chunk_index": chunk_idx,
                }
            )

        if not chunks:
            warning("Document does not contain any valid chunks.")
            raise ValueError("Document contains no valid chunks.")

        # 3. Insert new version WITHOUT deleting old version
        collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)

        # 4. Verify new chunks were inserted
        inserted = collection.get(ids=ids, include=[])

        if len(inserted["ids"]) != len(ids):
            warning("New chunk insertion verification failed.")
            raise RuntimeError("New chunk insertion verification failed.")

        success("New document version inserted successfully.")

        # 5. Delete old version only after verification
        if old_hash:
            Chunks.delete_old_chunks_version(
                collecion=collection, document=document, old_hash=old_hash
            )

    @staticmethod
    def load_chunks():
        documents: list[DocumentContent] = load_documents(settings.KB_FOLDER)
        for document in documents:
            Chunks.chunk_document(document=document, collection=collection)

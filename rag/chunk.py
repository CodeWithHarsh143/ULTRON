from rag.loader import load_documents
from config import settings
import json
import os
from rag.embedding import Embedding
from schemas.rag import DocumentChunk, DocumentContent
from utils.console import error, warning, info, success
from pydantic import ValidationError


class Chunks:
    @staticmethod
    def chunk_document(document: DocumentContent) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for chunk_id, part in enumerate(
            document.text.split("\n\n")
        ):  # split by paragraph
            part = part.strip()
            id: str = f"{document.id}_{chunk_id}"
            chunks.append(
                DocumentChunk(
                    source=document.source, chunk_id=id, text=part, size=len(part)
                )
            )

        return chunks

    @staticmethod
    def create_chunks() -> list[DocumentChunk]:
        documents: list[DocumentContent] = load_documents(settings.KB_FOLDER)
        chunks: list[DocumentChunk] = []

        for document in documents:
            chunks.extend(Chunks.chunk_document(document))

        return chunks

    @staticmethod
    def save_vector_store(chunks: list[DocumentChunk]) -> None:
        try:
            with open(settings.VECTOR_STORE_FILE, "w", encoding="utf-8") as file:
                json.dump([chunk.model_dump() for chunk in chunks], file, indent=4)

        except (OSError, TypeError, ValueError) as e:
            error(f"Failed to save vector store: {e}")
            raise

    @staticmethod
    def load_vector_store() -> list[DocumentChunk]:
        try:
            with open(settings.VECTOR_STORE_FILE, "r") as file:
                data = json.load(file)
            return [DocumentChunk.model_validate(chunk) for chunk in data]
        except FileNotFoundError:
            warning("Vector store file does not exist.")
            return []

        except json.JSONDecodeError as e:
            error(f"Invalid JSON in vector store: {e}")
            raise

        except ValidationError as e:
            error(f"Vector store validation failed: {e}")
            raise

        except OSError as e:
            error(f"Failed to read vector store: {e}")
            raise

        except TypeError as e:
            error(f"Invalid vector store data: {e}")
            raise

    @staticmethod
    def load_chunks() -> list[DocumentChunk]:
        if os.path.exists(settings.VECTOR_STORE_FILE):
            chunks: list[DocumentChunk] = Chunks.load_vector_store()  # load from store
            info(f"Loaded {len(chunks)} chunks from {settings.VECTOR_STORE_FILE}")
        else:
            chunks: list[DocumentChunk] = Chunks.create_chunks()
            chunks = Embedding.add_embedding(chunks, settings.EMBED_MODEL)
            Chunks.save_vector_store(chunks)  # save to store
            success(
                f"Created and embedded {len(chunks)} chunks and saved to {settings.VECTOR_STORE_FILE}"
            )

        return chunks

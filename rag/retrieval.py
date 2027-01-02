from schemas.rag import RagResults
from pydantic import ValidationError
from utils.console import error
from chromadb.api.models.Collection import Collection


def retrieve_chunks(
    query: str,
    collection: Collection,
    top_k: int = 5,
) -> list[RagResults]:

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    try:
        db_results = collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        retrieved_chunks: list[RagResults] = []

        documents = db_results["documents"][0] or []
        ids = db_results["ids"][0] or []
        metadatas = db_results["metadatas"][0] or []
        distances = db_results["distances"][0] or []

        for chunk_id, chunk, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            retrieved_chunks.append(
                RagResults(
                    text=chunk,
                    distance=float(distance),
                    chunk_id=chunk_id,
                    source=metadata.get("source", "Unknown"),
                    size=len(chunk),
                )
            )

        return retrieved_chunks

    except ValidationError as e:
        error(f"RAG result validation failed: {e}")
        raise

    except Exception as e:
        error(f"Chunk retrieval failed: {e}")
        raise

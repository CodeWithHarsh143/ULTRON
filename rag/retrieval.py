from rag.embedding import Embedding
from config import settings
from schemas.rag import DocumentChunk, RagResults
from pydantic import ValidationError
from utils.console import error


def retrieve_chunks(
    query: str, chunks: list[DocumentChunk], top_k: int = 5
) -> list[RagResults]:
    user_embed: list[float] = Embedding.get_embedding(query, settings.EMBED_MODEL)
    result: list[RagResults] = []
    try:
        for chunk in chunks:
            similarity_score: float = 0
            if chunk.vector:
                similarity_score = Embedding.cosine_similarity(user_embed, chunk.vector)

            result.append(
                RagResults(
                    chunk_id=chunk.chunk_id,
                    source=chunk.source,
                    similarity_score=similarity_score,
                    text=chunk.text,
                    size=chunk.size,
                )
            )

    except ValidationError as e:
        error(f"Rag result validation failed: {e}")
        raise

    result.sort(key=lambda rec: rec.similarity_score, reverse=True)

    return result[:top_k]

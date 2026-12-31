from rag.embedding import cosine_similarity, get_embedding


def retrieve_chunks(query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    user_embed: list[float] = get_embedding(query)
    result: list[dict] = []

    for chunk in chunks:
        similarity_score: float = cosine_similarity(user_embed, chunk["vector"])

        result.append(
            {
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "similarity_score": similarity_score,
                "text": chunk["text"],
                "size": len(chunk["text"]),
            }
        )

    result.sort(key=lambda rec: rec["similarity_score"], reverse=True)

    return result[:top_k]

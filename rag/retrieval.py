from rag.embedding import cosine_similarity, get_embedding


def retrieve_documents(query: str, documents: list[dict], top_k: int = 5) -> list[dict]:
    user_embed: list[float] = get_embedding(query)
    result: list[dict] = []

    for doc in documents:
        similarity_score: float = cosine_similarity(user_embed, doc["vector"])

        result.append(
            {
                "source": doc["source"],
                "similarity_score": similarity_score,
                "size": len(doc["text"]),
            }
        )

    result.sort(key=lambda rec: rec["similarity_score"], reverse=True)

    return result[:top_k]

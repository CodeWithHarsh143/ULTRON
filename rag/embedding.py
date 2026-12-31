from openai import APIError, OpenAI
from config import settings
from core.exceptions import LLMAPIError
import numpy

client = OpenAI(api_key=settings.API_KEY, base_url=settings.BASEURL)


def get_embedding(text: list, model: str):
    try:
        response = client.embeddings.create(model=model, input=text)
        return [item.embedding for item in response.data]
    except APIError as e:
        raise LLMAPIError(str(e))


def add_embedding(
    chunks: list[dict], embed_model: str, group_embed: int = 20
) -> list[dict]:
    chunk_size: int = len(chunks)
    for i in range(0, chunk_size, group_embed):
        group_chunk_size = min(chunk_size, i + group_embed)
        group_chunk_text: list[str] = []
        for j in range(i, group_chunk_size):
            group_chunk_text.append(chunks[j]["text"])
        group_chunk_embed = get_embedding(group_chunk_text, settings.EMBED_MODEL)
        for k, j in enumerate(range(i, group_chunk_size)):
            chunks[j]["vector"] = group_chunk_embed[k]
            chunks[j]["embed_model"] = embed_model
    return chunks


def cosine_similarity(A: list[float], B: list[float]) -> float:
    dot_prod = numpy.dot(A, B)
    norm_a = numpy.linalg.norm(A)
    norm_b = numpy.linalg.norm(B)
    return dot_prod / (norm_a * norm_b)

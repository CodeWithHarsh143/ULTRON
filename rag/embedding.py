from openai import APIError, OpenAI
from config import settings
from core.exceptions import LLMAPIError
import numpy

client = OpenAI(api_key=settings.API_KEY, base_url=settings.BASEURL)


def get_embedding(text):
    try:
        response = client.embeddings.create(model=settings.EMBED_MODEL, input=text)
        return response.data[0].embedding
    except APIError as e:
        raise LLMAPIError(str(e))


def add_embedding(
    chunks: list[dict], embed_model: str, group_embed: int = 20
) -> list[dict]:
    for chunk in chunks:
        vector: list = get_embedding(chunk["text"])
        chunk["vector"] = vector
        chunk["embed_model"] = embed_model

    return chunks


def cosine_similarity(A: list[float], B: list[float]) -> float:
    dot_prod = numpy.dot(A, B)
    norm_a = numpy.linalg.norm(A)
    norm_b = numpy.linalg.norm(B)
    return dot_prod / (norm_a * norm_b)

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


def add_embedding(documents: list[dict]) -> list[dict]:

    for doc in documents:
        vector: list = get_embedding(doc["text"])

        doc["vector"] = vector

    return documents


def cosine_similarity(A: list[float], B: list[float]) -> float:
    dot_prod = numpy.dot(A, B)
    norm_a = numpy.linalg.norm(A)
    norm_b = numpy.linalg.norm(B)
    return dot_prod / (norm_a * norm_b)

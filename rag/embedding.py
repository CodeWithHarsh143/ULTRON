import numpy
from openai import APIError, OpenAI

from config import settings
from core.exceptions import LLMAPIError
from utils.console import error, info, success
from schemas.rag import DocumentChunk

client = OpenAI(api_key=settings.API_KEY, base_url=settings.BASEURL)


class Embedding:
    @staticmethod
    def get_embedding(text: str, model: str) -> list[float]:

        try:
            response = client.embeddings.create(model=model, input=text)
            return response.data[0].embedding
        except APIError as e:
            raise LLMAPIError(f"Embedding API failed: {e}") from e

    @staticmethod
    def get_embeddings(texts: list[str], model: str) -> list[list[float]]:
        try:
            response = client.embeddings.create(model=model, input=texts)
        except APIError as e:
            raise LLMAPIError(f"Embedding API failed: {e}") from e

        embeddings = [item.embedding for item in response.data]
        if len(embeddings) != len(texts):
            raise ValueError(f"Expected {len(texts)} embeddings, got {len(embeddings)}")
        return embeddings

    @staticmethod
    def add_embedding(
        chunks: list[DocumentChunk], embed_model: str, group_embed: int = 20
    ) -> list[DocumentChunk]:
        if group_embed <= 0:
            raise ValueError("group_embed must be greater than 0")

        for start in range(0, len(chunks), group_embed):
            batch = chunks[start : start + group_embed]
            end = start + len(batch)
            # Color: Blue
            info(f"Embedding chunks {start + 1}-{end} of {len(chunks)}")

            try:
                vectors = Embedding.get_embeddings(
                    [chunk.text for chunk in batch], embed_model
                )
            except (LLMAPIError, ValueError) as e:
                # Color: Red
                error(f"Embedding failed for chunks {start + 1}-{end}: {e}")
                raise

            for chunk, vector in zip(batch, vectors):
                chunk.vector = vector
                chunk.embed_model = embed_model

        # Color: Green
        success(f"Embedded {len(chunks)} chunks")
        return chunks

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        if len(a) != len(b):
            raise ValueError(f"Vector size mismatch: {len(a)} vs {len(b)}")

        norm_product = numpy.linalg.norm(a) * numpy.linalg.norm(b)
        if norm_product == 0:
            raise ValueError(
                "Cosine similarity is undefined for a zero or empty vector"
            )

        return float(numpy.dot(a, b) / norm_product)

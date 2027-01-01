from pydantic import BaseModel


class DocumentChunk(BaseModel):
    source: str
    chunk_id: int
    text: str
    size: int
    vector: list[float] | None = None
    embed_model: str | None = None


class DocumentContent(BaseModel):
    source: str
    text: str
    size: int


class RagResults(BaseModel):
    source: str
    chunk_id: int
    text: str
    size: int
    similarity_score: float

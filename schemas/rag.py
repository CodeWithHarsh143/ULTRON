from pydantic import BaseModel


class DocumentChunk(BaseModel):
    source: str
    chunk_id: str
    text: str
    size: int
    vector: list[float] | None = None
    embed_model: str | None = None


class DocumentContent(BaseModel):
    document_id: str
    document_hash: str
    source: str
    text: str
    size: int


class RagResults(BaseModel):
    source: str
    chunk_id: str
    text: str
    size: int
    similarity_score: float

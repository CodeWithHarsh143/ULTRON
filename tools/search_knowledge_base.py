from pydantic import ValidationError
import time
from tools.base import BaseTool
from schemas.tool import SearchKnowledgeBaseArgs, ToolResult
from rag.retrieval import retrieve_chunks
from rag.chunk import Chunks
from schemas.rag import RagResults, DocumentChunk

TOOL_NAME = "search_knowledge_base"
TOOL_DESCRIPTION = "gives the top chunks of related data to the user query from the knowledge base files\n it suppored files likes pdfs,docx,txt"


class searchKnowledgeBase(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name=TOOL_NAME,
            description=TOOL_DESCRIPTION,
            parameters_schema=SearchKnowledgeBaseArgs.model_json_schema(),
        )

    async def execute(self, arguments: dict | None = None) -> ToolResult:

        start = time.perf_counter()

        def duration():
            return (time.perf_counter() - start) * 1000

        try:
            args = SearchKnowledgeBaseArgs.model_validate(arguments or {})
            query = args.query
            chunks: list[DocumentChunk] = Chunks.load_chunks()
            result: list[RagResults] = retrieve_chunks(query=query, chunks=chunks)
            return ToolResult(success=True, data=result, duration_ms=duration())
        except ValidationError as e:
            return ToolResult(
                success=False,
                error=f"Validation failed: {e.errors()}",
                duration_ms=duration(),
            )

        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                duration_ms=duration(),
            )

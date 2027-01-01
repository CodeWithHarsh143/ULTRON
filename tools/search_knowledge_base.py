from pydantic import ValidationError
import time
from tools.base import BaseTool
from schemas.tool import SearchKnowledgeBaseArgs, ToolResult
from rag.retrieval import retrieve_chunks
from rag.chunk import Chunks
from schemas.rag import RagResults, DocumentChunk
from utils.console import log, info, step

TOOL_NAME = "search_knowledge_base"
TOOL_DESCRIPTION = "Searches the Zorvex Technologies company knowledge base: leave, medical, HR, hiring, tech, incident reports and travel expense policies. Use it for any question about company policies or documents. Returns the most relevant passages with their source."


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
            log(f"knowledge base searching: {query}")
            blocks = []
            log("formatting the top chunks text")
            for res in result:
                info(f"{res.similarity_score:.2f}-{res.source} #{res.chunk_id}")
                header: str = f"[{res.source} [#{res.chunk_id}]]"
                block: str = f"{header}\n{res.text}"
                blocks.append(block)
            top_context_text: str = "\n\n".join(blocks)
            return ToolResult(
                success=True, data=top_context_text, duration_ms=duration()
            )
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

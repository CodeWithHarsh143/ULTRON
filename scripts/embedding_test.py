from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.retrieval import retrieve_chunks
from rag.chunk import load_chunks

# result = retrieve_documents("polices of medical leave", documents)
chunks = load_chunks()
result = retrieve_chunks("what are the hiring processes??", chunks)

for pos, res in enumerate(result):
    print(
        f"{pos + 1}. Source: {res['source']} ,Similiarity Score: {res['similarity_score']:.2f}, text:  {res['text']}"
    )

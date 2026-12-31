from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.loader import load_documents
from rag.embedding import add_embedding
from rag.retrieval import retrieve_documents
from config import settings

documents: list[dict] = load_documents(settings.KB_FOLDER)
documents = add_embedding(documents)
result = retrieve_documents("polices of medical leave", documents)
print(result)

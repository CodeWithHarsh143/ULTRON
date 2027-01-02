import chromadb
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag.embedding import Embedding
from config import settings

client = chromadb.Client()
zorvex_collection = client.create_collection(
    name="zorvex_technology", configuration={"hnsw": {"space": "cosine"}}
)
chunks = {
    "c0": "Leave Policy - Maternity Leave\nMaternity leave is 26 weeks of paid leave for the first two children.",
    "c1": "Medical Policy - Maternity Cover\nHospitalization for childbirth is covered up to 75,000 rupees.",
    "c2": "Travel Expense - Reimbursement\nSubmit expense claims within 30 days of the trip. Approved claims are reimbursed within 7 working days.",
    "c3": "Tech Docs - Deployment Windows\nProduction deployments are allowed on Tuesdays and Thursdays between 11 AM and 4 PM.",
}
ids: list[str] = list(chunks.keys())
documents = list(chunks.values())
own_embeddings = Embedding.get_embeddings(documents, settings.EMBED_MODEL)
own_embeddings = np.asarray(own_embeddings, dtype=np.float32)
zorvex_collection.add(ids=ids, documents=documents, embeddings=own_embeddings)
query_texts = "when is the production deployement allowed"
result = zorvex_collection.query(
    query_texts=[query_texts],
    n_results=1,
    query_embeddings=Embedding.get_embedding(query_texts, settings.EMBED_MODEL),
)
print(result["documents"])
 
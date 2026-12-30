import sys
from pathlib import Path

from openai import OpenAI, embeddings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings

client = OpenAI(api_key=settings.API_KEY, base_url=settings.BASEURL)


def get_embedding(text):
    response = client.embeddings.create(model="nomic-embed-text", input=text)
    return response.data[0].embedding


def cosine_similarity(a, b):
    dot_prod_a = 2

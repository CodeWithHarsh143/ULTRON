import chromadb

# 1. Client: data is saved to disk
client = chromadb.PersistentClient(path="./chroma_db")

# 2. Collection: like a table
collection = client.get_or_create_collection(
    name="docs",
    configuration={"hnsw": {"space": "cosine"}},  # default is l2
)

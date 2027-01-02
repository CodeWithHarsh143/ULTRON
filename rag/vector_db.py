import chromadb

client = chromadb.Client()
zorvex_collection = client.create_collection(
    name="zorvex_technology", configuration={"hnsw": {"space": "cosine"}}
)


class VectorDB:
    @staticmethod
    def add_document():
        pass

    @staticmethod
    def search_top_chunks():
        pass

import os
import chromadb
from chromadb.utils import embedding_functions


CHROMA_DIR = "chroma_db"


COLLECTION_NAME = "laptop_catalog"


EMBED_MODEL = "all-MiniLM-L6-v2"


def get_chroma_client() -> chromadb.PersistentClient:
    """
    Initializes a persistent ChromaDB client.
    This saves the database documents and embeddings to your local disk in the 'chroma_db' folder.
    """
    return chromadb.PersistentClient(path=CHROMA_DIR)


def get_embedding_function() -> embedding_functions.SentenceTransformerEmbeddingFunction:
    """
    Sets up the local sentence-transformer embedding model.
    Chroma uses this model to translate your text rows and queries into vectors automatically.
    """
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)


def get_collection(client: chromadb.PersistentClient) -> chromadb.Collection:
    """
    Gets the database collection (table) or creates one if it doesn't exist.
    """
    emb_fn = get_embedding_function()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=emb_fn
    )

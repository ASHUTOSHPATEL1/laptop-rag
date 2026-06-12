import pandas as pd
import vector_store

# Path to our dataset containing laptop catalog information
DATA_PATH = "laptops_cleaned.csv"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fills empty/missing values in our dataset with 'Unknown'.
    This prevents retrieval and generative errors down the pipeline.
    """
    return df.fillna("Unknown")


def row_to_text(row: pd.Series) -> str:
    """
    Converts a single laptop row (Pandas Series) into a structured sentence block.
    For example: 'Brand: Lenovo | Model: ThinkPad | Price: 55000 | ...'
    """
    parts = []
    for col in row.index:
        val = str(row[col]).strip()
        # Make the headers user-friendly (e.g. 'brand_name' -> 'Brand Name')
        col_name = col.replace("_", " ").title()
        parts.append(f"{col_name}: {val}")
    return " | ".join(parts)


def ingest_data() -> int:
    """
    Loads the laptops dataset, converts each row into a text document,
    generates embeddings, and stores them in the local ChromaDB database.
    """
    print("Starting Ingestion Process...")
    
    
    print("Step 1: Reading dataset CSV file...")
    df = pd.read_csv(DATA_PATH)
    
   
    print("Step 2: Cleaning missing fields...")
    df_cleaned = clean_data(df)
    
    
    print("Step 3: Compiling laptop rows to text documents...")
    documents = []
    metadatas = []
    ids = []
    
    for idx, row in df_cleaned.iterrows():
        doc_text = row_to_text(row)
        documents.append(doc_text)
        
       
        metadata = {
            "brand": str(row.get("brand_name", "Unknown")),
            "model": str(row.get("model", "Unknown")),
            "price": str(row.get("price", "Unknown")),
            "rating": str(row.get("rating", "Unknown"))
        }
        metadatas.append(metadata)
        # Store using the unique row index as its ID
        ids.append(str(idx))
        
    # 4. Connect to database
    print("Step 4: Connecting to local ChromaDB collection...")
    client = vector_store.get_chroma_client()
    collection = vector_store.get_collection(client)
    
    # 5. Clear old database items if any exist
    if collection.count() > 0:
        print("Clearing existing collection to start fresh...")
        client.delete_collection(name=vector_store.COLLECTION_NAME)
        # Re-fetch collection
        collection = vector_store.get_collection(client)
        
    # 6. Store documents (Chroma automatically calculates embeddings behind the scenes)
    print("Step 5: Embedding documents and writing to ChromaDB index...")
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    
    print(f"Ingestion successful! Loaded {len(documents)} laptops into the database.")
    return len(documents)


if __name__ == "__main__":
    ingest_data()

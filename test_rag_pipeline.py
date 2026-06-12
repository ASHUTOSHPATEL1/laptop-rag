import rag

def test_pipeline():
    query = "Recommend a laptop under 100000"
    print(f"Testing Query: {query}")
    print("-" * 50)
    
    result = rag.run_rag_pipeline(query, k=10)
    
    print("Answer:")
    print(result["answer"])
    print("-" * 50)
    
    print("Retrieved Laptops:")
    for idx, doc in enumerate(result["retrieved"], 1):
        meta = doc["metadata"]
        print(f"{idx}. {meta.get('brand')} {meta.get('model')} - Price: {meta.get('price')} - Distance: {round(doc['distance'], 3)}")

if __name__ == "__main__":
    test_pipeline()

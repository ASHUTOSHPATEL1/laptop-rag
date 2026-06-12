import os
import google.generativeai as genai
from dotenv import load_dotenv
import vector_store

# Step 1: Load environment variables
# We use load_dotenv() to read configuration options (like API keys) from the .env file.
load_dotenv()

# Step 2: Set the default API Key (supports Gemini and OpenRouter)
# Gemini keys start with 'AIzaSy', while OpenRouter keys start with 'sk-or-v1-'
# We default to the working OpenRouter key you provided.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()



def retrieve_top_k(query: str, k: int = 4) -> list:
    
    # Connect to the local ChromaDB database client
    client = vector_store.get_chroma_client()
    # Get our laptop specifications collection (table)
    collection = vector_store.get_collection(client)
    
    # Query ChromaDB using the question text.
    # ChromaDB will automatically convert the query text into an embedding (vector)
    # using our sentence-transformer model and look for the closest matches.
    results = collection.query(
        query_texts=[query],
        n_results=k
    )
    
    matched_docs = []
    # If we found any results, format them into a list of dictionaries for easier handling
    if results and results["documents"]:
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]
        for i in range(len(docs)):
            matched_docs.append({
                "text": docs[i],
                "metadata": metas[i],
                "distance": distances[i]
            })
    return matched_docs


def generate_answer(query: str, context_docs: list, api_key: str | None = None) -> str:
    
   
    context_text = "\n\n".join(
        [f"Laptop Spec Details:\n{doc['text']}" for doc in context_docs]
    )
    
    
    system_prompt = (
        "Instructions:\n"
        "You are a friendly and helpful laptop sales assistant. "
        "Answer the user's question using the provided context of laptop specs. "
        "Find the best matching laptops in the context based on the user's request (e.g. price, brand, features). "
        "Even if the laptops in the context do not perfectly match the user's criteria (like budget or exact specs), "
        "recommend the closest alternatives from the context and explain how they compare to what they asked for. "
        "If the user's question is completely unrelated to laptops or tech, kindly explain that you can "
        "only assist with laptop specifications and comparisons. "
        "Do not invent any specifications, prices, or ratings that are not explicitly present in the context.\n\n"
    )
    
    # 3. Create the final prompt with the system instructions, context, and query
    user_prompt = f"{system_prompt}Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer:"
    
    # 4. Resolve which API key to use (provided in UI or loaded from configuration/default)
    resolved_key = (api_key or GEMINI_API_KEY or "").strip()
    if not resolved_key:
        return "Error: API Key is missing. Please set it in the sidebar or check your .env file."
        
    # 5. Route to OpenRouter if the key is in OpenRouter format
    if resolved_key.startswith("sk-or-v1-"):
        import requests
        try:
            url = "https://openrouter.ai/api/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {resolved_key}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": "google/gemini-2.5-flash",
                "messages": [
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": 0.0,
                "max_tokens": 1000  # Restrict tokens to prevent billing/credit check errors on free tier
            }
            response = requests.post(url, headers=headers, json=payload)
            if response.status_code == 200:
                result_json = response.json()
                answer = result_json["choices"][0]["message"]["content"].strip()
                if not answer:
                    return "I don't know from the available info."
                return answer
            else:
                return f"Error calling OpenRouter API: HTTP {response.status_code} - {response.text}"
        except Exception as e:
            return f"Error calling OpenRouter API: {e}"
            
    # 6. Fallback to direct Gemini API using Google Generative AI package
    try:
        # Configure the Google GenAI library with our key
        genai.configure(api_key=resolved_key)
        # Load the Gemini model. We use gemini-2.0-flash as it is fast, cheap, and powerful.
        model = genai.GenerativeModel(model_name="gemini-2.0-flash")
        
        # Call the API to generate content
        response = model.generate_content(
            user_prompt,
            # We set temperature to 0.0 to make the output highly predictable and factual
            generation_config={"temperature": 0.0}
        )
        
        answer = response.text.strip()
        if not answer:
            return "I don't know from the available info."
        return answer
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error calling Gemini API: {e}"


def run_rag_pipeline(query: str, k: int = 4, api_key: str | None = None) -> dict:
    """
    Step 5: Unified Pipeline
    Orchestrates the entire RAG flow:
    1. Query ChromaDB to retrieve the most relevant laptops.
    2. Run similarity distance check (guardrail) to reject queries with poor matches.
    3. Call the LLM (Gemini or OpenRouter) to generate the factual response.
    """
    # 1. Retrieve top-k documents from ChromaDB
    retrieved = retrieve_top_k(query, k=k)
    
    # 2. Guardrail check:
    # If the distance is too large (L2 distance > 1.35), it means the query is too different
    # from any laptop specs we have, so we refuse to answer to prevent hallucination.
    if not retrieved or retrieved[0]["distance"] > 1.35:
        return {
            "answer": "I don't know from the available info.",
            "retrieved": retrieved
        }
        
    # 3. Generate the final answer using the LLM (OpenRouter/Gemini)
    answer = generate_answer(query, retrieved, api_key=api_key)
    
    # Local fallback option if the API has connection/billing issues
    if "Error calling Gemini" in answer or "Error calling OpenRouter" in answer:
        top_laptop = retrieved[0]
        answer = (
            f"[Local Fallback Answer - API Error] Best matched laptop: "
            f"{top_laptop['metadata'].get('brand')} {top_laptop['metadata'].get('model')} | "
            f"Specs: {top_laptop['text'][:200]}..."
        )
        
    return {
        "answer": answer,
        "retrieved": retrieved
    }

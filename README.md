# Laptop RAG Chatbot 💻

A local Retrieval-Augmented Generation (RAG) chatbot designed to answer user questions using a laptop catalog database. This application utilizes **ChromaDB** as a local vector database, **Sentence-Transformers** for generating local embeddings, and **Google Gemini** (or OpenRouter) for generating grounded, factual responses.

## Features
- **Local Embeddings & Vector Store**: Converts laptop specifications into vector embeddings using the local model `all-MiniLM-L6-v2` and indexes them in a persistent **ChromaDB** instance.
- **Grounded Responses**: Feeds retrieved laptop specs as context to the LLM (Gemini or OpenRouter), with strict instructions to prevent hallucinations.
- **Guardrails & Distance Check**: Automatically refuses out-of-scope or unrelated queries (e.g., "What are the rules of chess?") by returning: `"I don't know from the available info."` if the L2 distance similarity score is too poor.
- **Local Fallback**: Includes a robust error-handling fallback that returns the best matching laptop specs locally if there are network or API configuration errors.
- **Interactive UI**: A sleek, dark-themed Streamlit dashboard showing:
  - An interactive search/question engine.
  - Direct database ingestion controller.
  - Configurable retrieval parameters (Top K selection).
  - Predefined suggestion questions.
  - Snapshot viewer of the underlying CSV catalog dataset.

---

## File Structure
- [app.py](file:///c:/Users/lenovo/OneDrive/Desktop/python100/assingnment/app.py) - Streamlit user interface and dashboard styling.
- [rag.py](file:///c:/Users/lenovo/OneDrive/Desktop/python100/assingnment/rag.py) - RAG orchestration (similarity thresholding, LLM invocation, fallback routing).
- [vector_store.py](file:///c:/Users/lenovo/OneDrive/Desktop/python100/assingnment/vector_store.py) - Connection helper and local SentenceTransformer embedding settings.
- [ingest.py](file:///c:/Users/lenovo/OneDrive/Desktop/python100/assingnment/ingest.py) - Parses `laptops_cleaned.csv` and populates the vector store database.
- `laptops_cleaned.csv` - The source dataset containing clean specifications for various laptops.
- [test_rag_pipeline.py](file:///c:/Users/lenovo/OneDrive/Desktop/python100/assingnment/test_rag_pipeline.py) - Quick terminal test suite to verify pipeline functionality.
- [requirements.txt](file:///c:/Users/lenovo/OneDrive/Desktop/python100/assingnment/requirements.txt) - List of Python dependencies.
- [.gitignore](file:///c:/Users/lenovo/OneDrive/Desktop/python100/assingnment/.gitignore) - Prevents database cache, virtual environments, and `.env` files from leaking.

---

## Setup & Running Instructions

### 1. Install Dependencies
Make sure you have Python installed, then install the package requirements:
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a file named `.env` in the root of the project and add your API key:
```env
GEMINI_API_KEY=your_gemini_api_key_or_openrouter_key
```

### 3. Ingest the Data
Build the local vector index by embedding the CSV file:
```bash
python ingest.py
```

### 4. Run the Chatbot
Start the Streamlit application:
```bash
python -m streamlit run app.py
```

### 5. Run the Test Pipeline (Optional)
Run the test script to verify query retrieval and response generation in the terminal:
```bash
python test_rag_pipeline.py
```

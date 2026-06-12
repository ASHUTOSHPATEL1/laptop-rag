# Barista Express AI Assistant (Single-Product RAG Chatbot)

A local Retrieval-Augmented Generation (RAG) chatbot focused on the **Breville Barista Express (BES870XL) espresso machine**. This system leverages an assembled corpus (specs, manuals, FAQs, and reviews), utilizes **ChromaDB** as a local vector database, and uses the **Google Gemini API** for generating grounded answers.

## Features
- **Strict Grounding**: Refuses to answer out-of-scope or hallucinated queries by replying: `"I don't know from the available info."`
- **Domain Relevance**: Rapid filtering out of non-coffee, non-brewing, or unrelated machine model queries.
- **Local Vectors**: Uses local sentence-transformers embeddings (`all-MiniLM-L6-v2`) cached locally to create ChromaDB indices.
- **Gemini RAG**: Generates answers grounded solely in the retrieved context using `gemini-1.5-flash`.
- **Interactive UI**: A rich, coffee-themed Streamlit application with adjustable parameters (Top K, Distance Threshold) and visibility into the retrieved chunks.
- **Evaluation suite**: Includes a 15-question test set (10 in-scope, 5 out-of-scope) to verify RAG grounding accuracy.

## Files
- `app.py` - Coffee-themed Streamlit chatbot interface.
- `chatbot_rag.py` - Core RAG backend (retrieval, grounding threshold, Gemini API configuration).
- `prepare_index.py` - Parses the `corpus/` files, chunks them (~500 tokens with ~50 overlap), and stores them in ChromaDB.
- `evaluate.py` - Runs the 15-question test suite, prints results, and saves them to `results.csv`.
- `test_questions.json` - Evaluation questions (10 in-scope, 5 out-of-scope).
- `corpus/` - Knowledge base folder containing:
  - `spec_sheet.txt` - Technical specs.
  - `user_manual.txt` - Setup, dialing-in, frothing, and cleaning procedures.
  - `faq.txt` - Frequently asked questions.
  - `reviews.txt` - 18 realistic customer reviews (mixed sentiment).
- `requirements.txt` - Python package list.

## Setup Instructions

1. **Activate Virtual Environment** (recommended) and install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables**:
   Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY=your_google_gemini_api_key_here
   ```

3. **Build the local vector index**:
   ```bash
   python prepare_index.py
   ```

4. **Run the interactive Streamlit chatbot**:
   ```bash
   streamlit run app.py
   ```

5. **Run the evaluation script**:
   ```bash
   python evaluate.py
   ```

   This will verify RAG performance, output details of the 15-question test set, and write metrics to `results.csv`.

import os
from pathlib import Path
import streamlit as st
import pandas as pd

import ingest
import rag
import vector_store

# Configure Streamlit page layout
st.set_page_config(
    page_title="Laptop RAG Chatbot",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Tech theme using vanilla CSS)
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    .hero {
        padding: 2rem;
        border-radius: 20px;
        background: linear-gradient(135deg, #1e3a8a 0%, #312e81 100%);
        box-shadow: 0 10px 25px rgba(30, 58, 138, 0.3);
        margin-bottom: 2rem;
        border: 1px solid #2563eb;
    }
    .hero h1 {
        color: #60a5fa !important;
        margin-bottom: 0.5rem;
    }
    .card {
        background: #1e293b;
        border: 1px solid rgba(148, 163, 184, 0.1);
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
    }
    .stSlider label, .stTextInput label {
        color: #94a3b8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero">
      <h1>Laptop RAG Chatbot 💻</h1>
      <p>A simple, beginner-friendly RAG assistant that answers questions using the laptop catalog database.</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Sidebar settings
with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Top K Retrieval", min_value=1, max_value=12, value=6)
    
    st.subheader("🔑 Gemini API Configuration")
    api_key_input = st.text_input(
        "Gemini API Key",
        type="password",
        value=os.getenv("GEMINI_API_KEY", ""),
        placeholder="Enter AIzaSy... key",
        help="Get a free key from Google AI Studio (https://aistudio.google.com/)"
    )
    
    st.header("📦 Data Ingestion")
    index_exists = Path(vector_store.CHROMA_DIR).exists()
    if index_exists:
        st.success("Database Status: READY")
    else:
        st.warning("Database Status: NOT BUILT")
        
    if st.button("Build / Rebuild Vector Index", use_container_width=True):
        with st.spinner("Processing CSV and generating embeddings..."):
            try:
                count = ingest.ingest_data()
                st.success(f"Successfully indexed {count} laptops!")
                st.rerun()
            except Exception as e:
                st.error(f"Error during ingestion: {e}")

# Layout columns
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("💬 Ask About Laptops")
    
    # Predefined suggested questions in a selectbox dropdown
    suggestions = [
        "Select a suggested question...",
        "Recommend a laptop for gaming under 70000 with a dedicated GPU",
        "Which laptop has touch screen support?",
        "What are the rules of chess?"
    ]
    selected_sug = st.selectbox("Or select a suggested question:", suggestions)
    
    sug_q = ""
    if selected_sug != "Select a suggested question...":
        sug_q = selected_sug

    query = st.text_input(
        "Enter your question:", 
        value=sug_q,
        placeholder="e.g., Best laptop for college and coding under 50000"
    )
    submit = st.button("Ask Assistant", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
    
    if submit or query:
        if not query.strip():
            st.warning("Please enter a question first.")
        else:
            with st.spinner("Querying vector store and calling LLM..."):
                # Run the unified RAG pipeline (using internal or user-provided API key)
                result = rag.run_rag_pipeline(query, k=top_k, api_key=api_key_input)
                
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.subheader("💡 Answer")
            
            # Grounding trigger check styling
            if "I don't know from the available info" in result["answer"]:
                st.info(result["answer"])
            else:
                st.write(result["answer"])
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Show retrieved docs
            retrieved = result.get("retrieved", [])
            if retrieved:
                with st.expander("🔍 Retrieved Documents from ChromaDB"):
                    rows = []
                    for idx, doc in enumerate(retrieved, 1):
                        meta = doc["metadata"]
                        rows.append({
                            "Rank": idx,
                            "Laptop": f"{meta.get('brand')} {meta.get('model')}",
                            "Price (INR)": meta.get("price"),
                            "Rating": meta.get("rating"),
                            "Distance Score": round(doc["distance"], 3),
                            "Content": doc["text"][:150] + "..."
                        })
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with col2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📌 RAG System Rules")
    st.markdown(
        """
        - **Vector Embeddings**: Raw text is automatically embedded using the local model `all-MiniLM-L6-v2`.
        - **Retrieval**: ChromaDB retrieves the closest $k$ matching documents based on L2 similarity.
        - **Prompt Injection**: The model is locked to the context with a strict system instruction to prevent hallucination.
        - **Automatic Refusal**: Queries that are out-of-scope or yield poor similarity scores will immediately refuse to answer.
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📊 Catalog Snapshot")
    try:
        df = pd.read_csv(ingest.DATA_PATH)
        snapshot = df[["brand_name", "model", "price", "rating", "processor", "ram", "os"]].head(6)
        st.dataframe(snapshot, use_container_width=True, hide_index=True)
    except Exception:
        st.info("Upload or place laptops_cleaned.csv to show catalog snapshot.")
    st.markdown("</div>", unsafe_allow_html=True)

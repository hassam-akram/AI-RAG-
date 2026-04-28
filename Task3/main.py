import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma

# Suppress TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

load_dotenv()

PDF_FOLDER = "./pdfs"
FAISS_PERSIST_PATH = "./faiss_index"
CHROMA_PERSIST_PATH = "./chroma_db"

# Set up the Streamlit page layout
st.set_page_config(page_title="RAG Vector Store Tester", layout="wide")
st.title("🔍 RAG Vector Store Comparison")
st.markdown("Compare search results between **FAISS** and **Chroma** side-by-side.")

# --- CACHING FUNCTIONS ---
# This stops Streamlit from reloading the model and databases on every keystroke

@st.cache_resource(show_spinner="Loading Embedding Model...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@st.cache_resource(show_spinner="Loading or Building Databases...")
def get_vector_stores():
    embeddings = get_embeddings()
    
    # Check if databases already exist
    if os.path.exists(FAISS_PERSIST_PATH) and os.path.exists(CHROMA_PERSIST_PATH):
        faiss_store = FAISS.load_local(FAISS_PERSIST_PATH, embeddings, allow_dangerous_deserialization=True)
        chroma_store = Chroma(persist_directory=CHROMA_PERSIST_PATH, embedding_function=embeddings)
        return faiss_store, chroma_store, "Loaded from existing disk files."
        
    else:
        # Build new databases if they don't exist
        all_documents = []
        if not os.path.exists(PDF_FOLDER):
            os.makedirs(PDF_FOLDER)
            
        for filename in os.listdir(PDF_FOLDER):
            if filename.endswith(".pdf"):
                file_path = os.path.join(PDF_FOLDER, filename)
                loader = PyPDFLoader(file_path)
                all_documents.extend(loader.load())
                
        if not all_documents:
            st.warning("No PDFs found in the './pdfs' folder. Please add some and refresh.")
            return None, None, "No PDFs found."
            
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(all_documents)
        
        faiss_store = FAISS.from_documents(chunks, embeddings)
        faiss_store.save_local(FAISS_PERSIST_PATH)
        
        chroma_store = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_PERSIST_PATH)
        
        return faiss_store, chroma_store, f"Built new databases from {len(chunks)} chunks."

# --- INITIALIZE DATA ---
faiss_store, chroma_store, status_message = get_vector_stores()

# Sidebar for status
with st.sidebar:
    st.header("Database Status")
    st.success(status_message)
    if st.button("Clear Cache & Reload"):
        st.cache_resource.clear()
        st.rerun()

# --- USER INTERFACE ---
st.divider()

# 1. Search Bar
query = st.text_input("Enter your search query:", placeholder="e.g., What is machine learning?")

# 2. Search Button
if st.button("Search", type="primary"):
    if query and faiss_store and chroma_store:
        with st.spinner("Searching databases..."):
            
            # Fetch top 3 results
            faiss_results = faiss_store.similarity_search_with_score(query, k=3)
            chroma_results = chroma_store.similarity_search_with_score(query, k=3)
            
            # Create two columns for side-by-side comparison
            col1, col2 = st.columns(2)
            
            # Display FAISS Results
            with col1:
                st.subheader("🔵 FAISS Results")
                for i, (doc, score) in enumerate(faiss_results):
                    source = os.path.basename(doc.metadata.get('source', 'Unknown'))
                    with st.container(border=True):
                        st.markdown(f"**Result {i+1}** | **Score:** `{score:.4f}`")
                        st.markdown(f"📂 **File:** `{source}`")
                        st.info(doc.page_content.replace('\n', ' '))
                        
            # Display Chroma Results
            with col2:
                st.subheader("🟠 CHROMA Results")
                for i, (doc, score) in enumerate(chroma_results):
                    source = os.path.basename(doc.metadata.get('source', 'Unknown'))
                    with st.container(border=True):
                        st.markdown(f"**Result {i+1}** | **Score:** `{score:.4f}`")
                        st.markdown(f"📂 **File:** `{source}`")
                        st.success(doc.page_content.replace('\n', ' '))
    elif not query:
        st.warning("Please enter a search query first.")
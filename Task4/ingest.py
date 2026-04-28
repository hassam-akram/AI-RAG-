import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def build_vector_store():
    print("1. Loading sample data...")
    loader = TextLoader("sample_data.txt")
    docs = loader.load()

    print("2. Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    chunks = text_splitter.split_documents(docs)

    print("3. Initializing local Hugging Face Embeddings...")
    # This will download a small, fast embedding model to your machine (~80MB)
    hf_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print("4. Building Chroma DB...")
    # This creates the ./chroma_db folder
    Chroma.from_documents(
        documents=chunks,
        embedding=hf_embeddings,
        persist_directory="./chroma_db"
    )
    
    print("✅ Success! Your Hugging Face Chroma DB is ready.")

if __name__ == "__main__":
    build_vector_store()
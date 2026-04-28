import os
import time
import streamlit as st
from dotenv import load_dotenv

# LangChain Imports for RAG
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# Load environment variables (Hugging Face token)
load_dotenv()

# ==========================================
# 1. HELPER: Logging Function
# ==========================================
def log_session(query, answer, sources_list):
    """Saves the interaction to a timestamped file."""
    if not os.path.exists("logs"):
        os.makedirs("logs")
        
    timestamp = time.strftime("%Y%m%d")
    log_file = f"logs/session_{timestamp}.txt"
    
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] User: {query}\n")
        f.write(f"[{time.strftime('%H:%M:%S')}] AI: {answer}\n")
        f.write(f"Sources Used: {sources_list}\n")
        f.write("-" * 50 + "\n")

# ==========================================
# 2. RAG PIPELINE: Load, Split, Embed, Store
# ==========================================
@st.cache_resource # This ensures data is only processed once on startup
def initialize_rag_pipeline():
    # Load
    loader = PyPDFDirectoryLoader("data")
    documents = loader.load()
    
    if not documents:
        return None, []
        
    # Split
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)
    
    # Embed & Store (Using free HuggingFace Embeddings)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory="./chroma_db" # Persisting database to disk
    )
    
    # Create Retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    return retriever, documents

# ==========================================
# 3. CHAIN SETUP: LLM + Prompt
# ==========================================
@st.cache_resource
def setup_chain(_retriever):
    # Free Hugging Face LLM (Mistral is great for Q&A)
    llm = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.3",
        task="text-generation",
        temperature=0.1,
    )
    
    # ChatPromptTemplate with {context} and {input}
    system_prompt = (
        "You are an AI assistant for a Job Screening Portal. "
        "Use the following context to answer the user's question clearly. "
        "If you don't know the answer, just say you don't know.\n\n"
        "Context: {context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    # create_stuff_documents_chain + create_retrieval_chain
    stuff_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(_retriever, stuff_chain)
    
    return rag_chain

# ==========================================
# 4. STREAMLIT UI
# ==========================================
st.title("📄 AI Job Screening Portal (RAG)")

# Initialize Backend
retriever, raw_docs = initialize_rag_pipeline()

if not retriever:
    st.warning("No PDFs found! Please put PDF files inside the `data/` folder and refresh.")
    st.stop()

rag_chain = setup_chain(retriever)

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat Input Area
user_input = st.chat_input("Ask a question, or type /sources")

if user_input:
    # 1. Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
        
    # 2. Check for the "/sources" special command
    if user_input.strip() == "/sources":
        # Extract unique filenames from the raw documents
        unique_files = set([doc.metadata.get("source", "Unknown") for doc in raw_docs])
        sources_text = "### 📂 Currently Indexed Documents:\n"
        for file in unique_files:
            sources_text += f"- `{file}`\n"
            
        with st.chat_message("assistant"):
            st.markdown(sources_text)
        st.session_state.messages.append({"role": "assistant", "content": sources_text})
        
    # 3. Handle Normal Q&A
    else:
        with st.chat_message("assistant"):
            # Run the RAG Chain
            response = rag_chain.invoke({"input": user_input})
            answer = response["answer"]
            st.markdown(answer)
            
            # Print Source Filenames and Chunk Previews
            st.markdown("---")
            st.markdown("**🔍 Sources Used:**")
            
            used_sources = []
            for doc in response["context"]:
                filename = doc.metadata.get('source', 'Unknown File')
                preview = doc.page_content[:150].replace('\n', ' ') + "..." # Clean snippet
                
                st.info(f"**File:** {filename}\n\n**Preview:** {preview}")
                used_sources.append(f"{filename} (Preview: {preview})")
            
        # Save assistant message to state and log the interaction
        st.session_state.messages.append({"role": "assistant", "content": answer})
        log_session(user_input, answer, " | ".join(used_sources))
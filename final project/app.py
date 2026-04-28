import streamlit as st
import os
import datetime
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from ingest import ingest_documents
from logger import get_logger

# Initialize environment and logger
load_dotenv()
logger = get_logger(__name__)

st.set_page_config(page_title="RAG Intelligence Terminal", layout="wide")

# Ensure required directories exist
os.makedirs("reports", exist_ok=True)

# ---------------------------------------------------------
# Application State & Setup
# ---------------------------------------------------------
@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    if os.path.exists("chroma_db") and os.listdir("chroma_db"):
        return Chroma(persist_directory="chroma_db", embedding_function=embeddings)
    return None

llm = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model_name="llama3-8b-8192")
db = load_vectorstore()

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def run_safety_check(user_query: str) -> bool:
    """Routes the query through an AI safety check before processing."""
    logger.info(f"Running safety check on query: {user_query}")
    safety_prompt = ChatPromptTemplate.from_template(
        "You are a strict security guardrail. Is the following user query asking for malicious, harmful, "
        "or strictly prohibited code/information? Answer ONLY with 'SAFE' or 'UNSAFE'.\nQuery: {query}"
    )
    chain = safety_prompt | llm
    response = chain.invoke({"query": user_query}).content.strip().upper()
    is_safe = "UNSAFE" not in response
    logger.info(f"Safety check result: {'PASS' if is_safe else 'FAIL'}")
    return is_safe

def generate_session_report():
    """Generates a timestamped markdown file of the current session."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = f"reports/session_report_{timestamp}.md"
    
    with open(filepath, "w") as f:
        f.write(f"# Document Intelligence Terminal - Session Report\n")
        f.write(f"**Date/Time:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        
        for msg in st.session_state.messages:
            role = "User" if msg["role"] == "user" else "System"
            f.write(f"### {role}\n{msg['content']}\n\n")
            
            if role == "System" and "sources" in msg:
                f.write("**Sources Cited:**\n")
                for src in msg["sources"]:
                    f.write(f"- *File:* {src['source']} | *Distance Score:* {src['score']:.4f}\n")
                    f.write(f"  *Preview:* {src['content']}...\n")
                f.write("\n")
                
    logger.info(f"Session report generated: {filepath}")
    return filepath

# ---------------------------------------------------------
# Sidebar UI
# ---------------------------------------------------------
with st.sidebar:
    st.title("Terminal Controls")
    
    if st.button("Ingest Documents from ./data"):
        with st.spinner("Processing files..."):
            success = ingest_documents()
            if success:
                st.success("Documents successfully ingested and embedded!")
                st.rerun() # Refresh to load the new vector store
            else:
                st.warning("No new documents found or ingestion failed. Check logs.")

    if st.button("Export Session Report"):
        if st.session_state.messages:
            filepath = generate_session_report()
            st.success(f"Report saved to `{filepath}`")
        else:
            st.warning("No conversation to export.")
            
    st.markdown("---")
    st.info("**Vector Store Status:**\n" + ("Active" if db else "Empty - Please ingest data."))

# ---------------------------------------------------------
# Main Chat UI
# ---------------------------------------------------------
st.title("RAG-Powered Document Intelligence")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # Display sources if available
        if message["role"] == "assistant" and "sources" in message and message["sources"]:
            with st.expander("View Source Chunks & Similarity Scores"):
                for idx, src in enumerate(message["sources"]):
                    # Note: Chroma uses L2 distance by default. Lower score = higher similarity.
                    st.markdown(f"**Source {idx+1}:** `{src['source']}` (Distance Score: `{src['score']:.4f}`)")
                    st.text(src['content'])

# Handle new user input
if prompt := st.chat_input("Query the document database..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if not db:
            error_msg = "The document database is empty. Please add files to the `data/` folder and click 'Ingest Documents'."
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
            st.stop()

        # 1. Safety Check
        with st.spinner("Running safety check..."):
            if not run_safety_check(prompt):
                block_msg = "Query blocked by AI Safety Check. Please refine your request."
                st.error(block_msg)
                st.session_state.messages.append({"role": "assistant", "content": block_msg})
                logger.warning(f"Blocked unsafe user query: {prompt}")
                st.stop()

        # 2. RAG Retrieval
        with st.spinner("Searching documents..."):
            logger.info(f"Executing RAG query: {prompt}")
            
            # Use similarity_search_with_score to get the similarity rankings
            docs_and_scores = db.similarity_search_with_score(prompt, k=4)
            
            context_text = "\n\n---\n\n".join([doc.page_content for doc, _ in docs_and_scores])
            
            # Format sources for display
            sources_data = [
                {
                    "source": doc.metadata.get("source", "Unknown"),
                    "score": score, # Lower is better in default Chroma L2 distance
                    "content": doc.page_content[:200]
                }
                for doc, score in docs_and_scores
            ]

        # 3. Answer Generation
        with st.spinner("Generating answer..."):
            qa_prompt = ChatPromptTemplate.from_template(
                "Answer the following question based ONLY on the provided context. If the answer is not in the context, say 'I cannot find the answer in the provided documents.'\n\n"
                "Context: {context}\n\n"
                "Question: {question}"
            )
            
            chain = qa_prompt | llm
            response = chain.invoke({"context": context_text, "question": prompt})
            answer = response.content
            
            st.markdown(answer)
            
            # Display Sources inline for the immediate query
            with st.expander("View Source Chunks & Distance Scores (Lower is better)"):
                for idx, src in enumerate(sources_data):
                    st.markdown(f"**Source {idx+1}:** `{src['source']}` (Distance Score: `{src['score']:.4f}`)")
                    st.text(src['content'])
            
            # 4. Save to session state
            st.session_state.messages.append({
                "role": "assistant", 
                "content": answer,
                "sources": sources_data
            })
            logger.info("Successfully answered query.")
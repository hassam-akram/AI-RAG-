import streamlit as st
import pandas as pd
import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain.retrievers.multi_query import MultiQueryRetriever
import os

# --- UI Setup ---
st.set_page_config(page_title="HF RAG Benchmarker", layout="wide")
st.title("🔍 Pure Hugging Face Retrieval Benchmarker")
st.markdown("100% open-source retrieval benchmarking. No OpenAI required.")

# --- Sidebar ---
with st.sidebar:
    st.header("Configuration")
    st.markdown("""
    To run the `MultiQueryRetriever`, you need a free Hugging Face token to generate query variations.
    1. Go to [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
    2. Create a "Read" token and paste it below.
    """)
    hf_token = st.text_input("Hugging Face Token (hf_...)", type="password")
    
    st.divider()
    st.info("Make sure you have run `python ingest.py` first to generate the local './chroma_db' folder!")

# --- Main App ---
default_queries = """What is the main purpose of LangChain?
How do vector stores and retrievers differ?
Explain the concept of Maximum Marginal Relevance."""

queries_input = st.text_area("Test Queries (Enter one per line):", value=default_queries, height=100)
test_queries = [q.strip() for q in queries_input.split('\n') if q.strip()]

if st.button("🚀 Run Benchmark", type="primary"):
    if not os.path.exists("./chroma_db"):
        st.error("Could not find './chroma_db'. Please run `python ingest.py` first.")
    elif not test_queries:
        st.error("Please enter at least one test query.")
    elif not hf_token:
        st.error("Please enter your Hugging Face token in the sidebar for the MultiQuery model.")
    else:
        # Set token for the LangChain HuggingFaceEndpoint
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = hf_token

        with st.spinner('Running purely open-source retrieval strategies...'):
            try:
                # 1. Load Chroma Vector Store (Local Embeddings)
                hf_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=hf_embeddings)

                # 2. Configure Strategies
                retriever_sim = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})
                retriever_mmr = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 3, "fetch_k": 10})
                retriever_threshold = vectorstore.as_retriever(
                    search_type="similarity_score_threshold", search_kwargs={"k": 3, "score_threshold": 0.3}
                )
                
                # Use a free open-source LLM via Hugging Face Inference API for query generation
                llm = HuggingFaceEndpoint(
                    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
                    temperature=0.1,
                    max_new_tokens=50
                )
                retriever_mq = MultiQueryRetriever.from_llm(retriever=retriever_sim, llm=llm)

                strategies = {
                    "Standard_Similarity": retriever_sim,
                    "MMR": retriever_mmr,
                    "Score_Threshold": retriever_threshold,
                    "MultiQuery (Mistral-7B)": retriever_mq
                }

                # 3. Run Benchmark
                log_data = []
                for strategy_name, retriever in strategies.items():
                    for query in test_queries:
                        retrieved_docs = retriever.invoke(query)
                        for doc in retrieved_docs:
                            log_data.append({
                                "Strategy": strategy_name,
                                "Query": query,
                                "Chunk_Content": doc.page_content,
                            })

                # 4. Display Results
                st.success("Benchmarking Complete!")
                df_results = pd.DataFrame(log_data)
                st.dataframe(df_results, use_container_width=True)

                # 5. Provide Download Button
                csv = df_results.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download CSV Results",
                    data=csv,
                    file_name='hf_retrieval_benchmark.csv',
                    mime='text/csv',
                )

            except Exception as e:
                st.error(f"An error occurred: {e}")
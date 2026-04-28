Task: 
● Retrieval Strategy Benchmarker: Using a pre-built Chroma vector store from Day 3, 
wrap it with .as_retriever() and configure four retrieval strategies: standard 
similarity with k=3, MMR with fetch_k=10, a MultiQueryRetriever that generates 
3 query variants, . Run the same 3 test queries through all strategies. Log every 
retrieved chunk, its source, and its score to a CSV file with the retriever name as a 
column — making it easy to compare which strategy returns the most relevant and 
diverse results.
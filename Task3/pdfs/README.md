Task: 
● Searchable Document Store: Load and chunk a set of at least 3 different PDF files 
using RecursiveCharacterTextSplitter. Embed all chunks using 
HuggingFaceEmbeddings and store them in both a FAISS index and a Chroma 
collection with persistence enabled. Accept a search query from the terminal and run 
similarity_search_with_score() against both stores. Print the top 3 results from 
each store side by side — showing chunk content, source filename from metadata, and 
similarity score. Reload the persisted stores on the second run to confirm persistence 
works. All credentials in .env. 
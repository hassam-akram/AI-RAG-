Task: 
● Multi-Source Document Ingestion Pipeline: Build a terminal tool that accepts a folder 
path and loads .txt, .pdf, and .csv files using their respective LangChain loaders via 
DirectoryLoader. Also load one live URL using WebBaseLoader. Print each loaded 
Document's page_content preview (first 200 characters) and its full metadata dict to 
the terminal. Count and display total documents loaded per source type. All file paths 
stored in a .env file. 
Task: 
● AI Job Screening Portal — RAG Edition: Build a terminal chatbot that accepts a folder 
of PDF documents (e.g. policy docs, manuals, or reports). On startup, load, chunk, 
embed, and persist all documents into a Chroma vector store. Use 
create_retrieval_chain() with create_stuff_documents_chain() for 
single-turn Q&A. After every answer, print the source filenames and chunk previews 
used to generate it. Add a /sources command to list all indexed documents. All 
credentials in .env, all sessions logged to a timestamped file. 
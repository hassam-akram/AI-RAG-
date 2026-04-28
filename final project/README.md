Final Project — RAG-Powered Document Intelligence Terminal 
(Terminal Based): 
The engineering team needs a terminal application to query and analyse a large collection of 
documents end to end. It must accept raw files (PDFs, TXTs, CSVs) from a designated input 
folder, automatically load and chunk them using appropriate LangChain document loaders and 
text splitters, embed and persist all chunks into a vector store, expose a conversational RAG 
interface where the user can ask questions, route every AI call through a safety check, rank and 
display retrieved source chunks with their similarity scores alongside each answer, and 
generate a timestamped session report of all questions asked, answers returned, and sources 
cited — all activity logged cleanly to a file, and all credentials secured in a .env config.
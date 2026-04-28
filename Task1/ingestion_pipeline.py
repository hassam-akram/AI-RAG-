import os
from dotenv import load_dotenv

# 1. Silence all TensorFlow/Keras warnings
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3" # This silences the deprecation warnings
# Identify your script to web servers to prevent User-Agent warnings
os.environ["USER_AGENT"] = "My-Local-Ingestion-Pipeline/1.0" 

# Import the loaders
from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
    CSVLoader,
    WebBaseLoader
)

# 2. Load the variables from the .env file
load_dotenv()
folder_path = os.getenv("FOLDER_PATH")
target_url = os.getenv("TARGET_URL")

def main():
    print(f"Starting pipeline...\nReading from folder: {folder_path}")
    print(f"Reading from URL: {target_url}\n")

    # 3. Setup the Loaders
    
    # TXT files usually behave well with utf-8
    txt_loader = DirectoryLoader(
        folder_path, 
        glob="**/*.txt", 
        loader_cls=TextLoader,
        loader_kwargs={'encoding': 'utf-8'}
    )
    
    # PDFs don't need encoding settings (they are binary files)
    pdf_loader = DirectoryLoader(
        folder_path, 
        glob="**/*.pdf", 
        loader_cls=PyPDFLoader
    )
    
    # CSVs can be messy. We tell it to auto-detect the encoding using chardet!
    csv_loader = DirectoryLoader(
        folder_path, 
        glob="**/*.csv", 
        loader_cls=CSVLoader,
        loader_kwargs={'autodetect_encoding': True} # <--- THE MAGIC FIX
    )
    
    # Setup the WebBaseLoader for the URL
    web_loader = WebBaseLoader(target_url)

    # 4. Eager Load the documents into memory (.load())
    print("Loading documents... (this might take a moment)\n")
    txt_docs = txt_loader.load()
    pdf_docs = pdf_loader.load()
    csv_docs = csv_loader.load()
    web_docs = web_loader.load()

    # Group them together to make printing and counting easier
    loaded_sources = [
        ("TXT", txt_docs),
        ("PDF", pdf_docs),
        ("CSV", csv_docs),
        ("WEB", web_docs)
    ]

    # 5. Print Previews and Metadata
    print("--- DOCUMENT PREVIEWS ---")
    for source_type, docs_list in loaded_sources:
        for doc in docs_list:
            print(f"\n[Source Type: {source_type}]")
            
            # Slice the first 200 characters of page_content and replace newlines with spaces
            preview = doc.page_content[:200].replace("\n", " ") 
            print(f"Preview: {preview}...")
            
            # Print the full metadata dictionary
            print(f"Metadata: {doc.metadata}")
            print("-" * 40)
    
    # 6. Count and Display Total Documents Loaded Per Source Type
    print("\n--- SUMMARY: TOTAL DOCUMENTS LOADED ---")
    for source_type, docs_list in loaded_sources:
        print(f"{source_type} Files: {len(docs_list)}")

if __name__ == "__main__":
    main()
import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter
)

# ==========================================
# 1. SETUP: Define our Chunking Rules
# ==========================================
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Initialize the three splitters we discussed
splitters = {
    "RecursiveCharacter": RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, 
        chunk_overlap=CHUNK_OVERLAP
    ),
    "BasicCharacter": CharacterTextSplitter(
        chunk_size=CHUNK_SIZE, 
        chunk_overlap=CHUNK_OVERLAP,
        separator="\n" # Basic splitter needs a separator to know where to cut
    ),
    "Token": TokenTextSplitter(
        chunk_size=CHUNK_SIZE, 
        chunk_overlap=CHUNK_OVERLAP
    )
}

# ==========================================
# 2. HELPER FUNCTION: Analyze and Format Data
# ==========================================
def analyze_chunks(splitter_name, splitter, documents, file_type):
    """
    This function takes a splitter and raw documents, uses split_documents(),
    calculates the stats, and creates a formatted text block for our report.
    """
    # Use split_documents() because we are passing Document objects, not raw strings
    chunks = splitter.split_documents(documents)
    
    if not chunks:
        return f"No chunks generated for {file_type} using {splitter_name}.\n\n"

    # Calculate statistics
    lengths = [len(chunk.page_content) for chunk in chunks]
    total_chunks = len(chunks)
    min_len = min(lengths)
    max_len = max(lengths)
    avg_len = sum(lengths) / total_chunks

    # Format the summary for this specific test
    report_text = f"=== {file_type} File | Splitter: {splitter_name} ===\n"
    report_text += f"Total Chunks : {total_chunks}\n"
    report_text += f"Min Length   : {min_len} characters/tokens\n"
    report_text += f"Max Length   : {max_len} characters/tokens\n"
    report_text += f"Avg Length   : {avg_len:.0f} characters/tokens\n\n"
    
    # Display the first 3 chunks to visualize boundaries and overlap
    report_text += "--- First 3 Chunks (Visualize Boundaries & Overlap) ---\n"
    for i in range(min(3, total_chunks)):
        report_text += f"[CHUNK {i+1} START]\n"
        report_text += f"{chunks[i].page_content}\n"
        report_text += f"[CHUNK {i+1} END]\n\n"
        
    report_text += "="*60 + "\n\n"
    return report_text

# ==========================================
# 3. MAIN EXECUTION: Load Files & Run
# ==========================================
def main():
    # Make sure you have these dummy files in your folder!
    pdf_file = "sample.pdf"
    md_file = "sample.md"

    # Load the documents
    print("Loading documents...")
    pdf_docs = PyPDFLoader(pdf_file).load() if os.path.exists(pdf_file) else []
    md_docs = TextLoader(md_file).load() if os.path.exists(md_file) else []

    if not pdf_docs and not md_docs:
        print("Error: Please provide 'sample.pdf' or 'sample.md' in the directory.")
        return

    final_report = "CHUNK QUALITY ANALYZER REPORT\n"
    final_report += f"Configuration -> Chunk Size: {CHUNK_SIZE}, Chunk Overlap: {CHUNK_OVERLAP}\n"
    final_report += "="*60 + "\n\n"

    # Loop through each splitter and analyze both files
    print("Analyzing and splitting text...")
    for name, splitter in splitters.items():
        if pdf_docs:
            final_report += analyze_chunks(name, splitter, pdf_docs, "PDF")
        if md_docs:
            final_report += analyze_chunks(name, splitter, md_docs, "MARKDOWN")

    # Save the results to a text file
    report_filename = "chunk_comparison_report.txt"
    with open(report_filename, "w", encoding="utf-8") as f:
        f.write(final_report)

    print(f"Done! Open '{report_filename}' to see the differences.")

if __name__ == "__main__":
    main()
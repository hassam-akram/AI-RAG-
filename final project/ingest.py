import os
import glob
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from logger import get_logger

load_dotenv()
logger = get_logger(__name__)

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"

def get_loader(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return PyPDFLoader(file_path)
    elif ext == ".txt":
        return TextLoader(file_path)
    elif ext == ".csv":
        return CSVLoader(file_path)
    else:
        logger.warning(f"Unsupported file format: {file_path}")
        return None

def ingest_documents():
    logger.info("Starting document ingestion process.")
    
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        logger.info(f"Created '{DATA_DIR}' directory. Please add files and run again.")
        return False

    files = glob.glob(f"{DATA_DIR}/*")
    if not files:
        logger.info("No files found in the data directory.")
        return False

    documents = []
    for file in files:
        loader = get_loader(file)
        if loader:
            try:
                documents.extend(loader.load())
                logger.info(f"Successfully loaded {file}")
            except Exception as e:
                logger.error(f"Error loading {file}: {e}")

    if not documents:
        return False

    # Chunking
    logger.info("Splitting documents into chunks.")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    logger.info(f"Created {len(chunks)} chunks.")

    # Embedding and Persisting
    logger.info("Initializing HuggingFace embeddings.")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    logger.info("Persisting chunks to ChromaDB.")
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    logger.info("Ingestion complete.")
    return True
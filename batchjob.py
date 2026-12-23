from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "document" / "tcs.pdf"
FAISS_PATH = BASE_DIR / "faiss_index"

# Load PDF
print("PDF path:", PDF_PATH)
print("PDF exists:", PDF_PATH.is_file())

loader = PyPDFLoader(str(PDF_PATH))
documents = loader.load()
print("Total pages:", len(documents))

# Split PDF into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=500
)
mychunks = splitter.split_documents(documents)
print("Total chunks:", len(mychunks))

# Create embeddings and FAISS index
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

vector_store = FAISS.from_documents(
    documents=mychunks,
    embedding=embeddings
)

vector_store.save_local(str(FAISS_PATH))
print("Successfully saved PDF into FAISS database.")

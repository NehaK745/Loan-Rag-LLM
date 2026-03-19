from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Load PDF
pdf_path = Path(__file__).parent / "bank_statement_clean.pdf"
loader = PyPDFLoader(file_path=pdf_path)
docs = loader.load()

print("Pages:", len(docs))

# Create splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,     # size of each chunk
    chunk_overlap=100   # overlap for context continuity
)

# Split into chunks
chunks = splitter.split_documents(docs)

print("Chunks created:", len(chunks))

# Create embedding model (local)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Store chunks in Chroma
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"
)

print("✅ Vector DB created")



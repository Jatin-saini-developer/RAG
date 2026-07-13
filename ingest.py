from dotenv import load_dotenv

# pyrefly: ignore [missing-import]
from langchain_community.document_loaders import Docx2txtLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
# pyrefly: ignore [missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# -------------------------------
# Load Document
# -------------------------------

loader = Docx2txtLoader("data/ZeroDay_Context.docx")
documents = loader.load()

print(f"Loaded {len(documents)} document(s)")

# -------------------------------
# Split into Chunks
# -------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")

# -------------------------------
# Embedding Model
# -------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"   # Use the model that worked for you
)

# -------------------------------
# Store inside Qdrant
# -------------------------------

vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    path="./qdrant_db",
    collection_name="zeroday",
)

print("\n Successfully stored everything inside Qdrant!")
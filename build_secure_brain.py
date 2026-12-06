import os

from dotenv import load_dotenv
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY", "")
import chromadb
from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core import Settings

# 1. Setup Embedding Model
Settings.embed_model = GeminiEmbedding(model_name="models/gemini-embedding-001")

# 2. Create Documents with Security Metadata
doc_ceo = Document(
    text="CONFIDENTIAL: The company is acquiring Stark Industries next month for $5 Billion.", 
    metadata={"clearance": "CEO"}
)
doc_intern = Document(
    text="GENERAL: The office WiFi password is 'coffee123'.", 
    metadata={"clearance": "Intern"}
)

# 3. Build a Secure ChromaDB Vault
print("Building Secure Vault...")
db = chromadb.PersistentClient(path="./chroma_secure")
chroma_collection = db.get_or_create_collection("secure_index")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

VectorStoreIndex.from_documents([doc_ceo, doc_intern], storage_context=storage_context)
print("--- Secure Vault Locked and Loaded! ---")
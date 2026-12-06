import os
import chromadb
import google.generativeai as genai
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.gemini import GeminiEmbedding

# 1. SETUP THE AI BRAIN
from dotenv import load_dotenv
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY", "")
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

print("Setting up the AI Engine...")
Settings.llm = Gemini(model="models/gemini-3-flash-preview")
Settings.embed_model = GeminiEmbedding(model_name="models/gemini-embedding-001")

# 2. SETUP THE EXTERNAL RAM (ChromaDB Vector Database)
print("Initializing ChromaDB Vector Database...")
db = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = db.get_or_create_collection("capstone_index")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# 3. READ THE PDF & COMPRESS DATA
print("Reading the PDF and bypassing Static ML...")
documents = SimpleDirectoryReader(input_files=["test.pdf"]).load_data()

# 4. CREATE THE COORDINATE INDEX
print("Building the Surrogate-Index (This takes a few seconds)...")
index = VectorStoreIndex.from_documents(
    documents, 
    storage_context=storage_context
)

print("\nSUCCESS! Your PDF has been indexed into external RAM!")

# 5. TEST THE SYSTEM
print("\n--- Testing the Target Retrieval ---")
query_engine = index.as_query_engine()

# I set a general question, but feel free to change it!
question = "What is the main topic of this document?"
print(f"Question: {question}")

response = query_engine.query(question)
print(f"\nAI Answer: {response}")

#You just built a fully functional RAG (Retrieval-Augmented Generation) architecture from scratch. Your Python script successfully:
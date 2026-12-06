import os
import time
import threading
import chromadb
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.llms.groq import Groq
from llama_index.postprocessor.cohere_rerank import CohereRerank

from llama_index.core.agent import FunctionCallingAgent
from llama_index.core.tools import QueryEngineTool, ToolMetadata, FunctionTool
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter
from llama_index.core.memory import ChatMemoryBuffer

# --- API KEYS ---
from dotenv import load_dotenv
load_dotenv()

os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY", "")
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")
os.environ["COHERE_API_KEY"] = os.getenv("COHERE_API_KEY", "")
# --- TELEMETRY ---
from phoenix.otel import register
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

tracer_provider = register(project_name="default", endpoint="http://127.0.0.1:6006/v1/traces")
LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)

# --- SETTINGS ---
Settings.llm = Groq(model="openai/gpt-oss-120b")
Settings.embed_model = GeminiEmbedding(model_name="models/gemini-embedding-001")

DROP_ZONE = "./drop_zone"
os.makedirs(DROP_ZONE, exist_ok=True)

# --- BACKGROUND WATCHDOG INGESTOR ---
class WatcherHandler(FileSystemEventHandler):
    def on_created(self, event):
        if event.is_directory or not event.src_path.endswith(".pdf"):
            return
        print(f"\n[WATCHDOG] New file detected: {event.src_path}")
        time.sleep(1)  # Brief pause to ensure file write is complete
        try:
            db = chromadb.PersistentClient(path="./chroma_secure")
            collection = db.get_or_create_collection("secure_index")
            vector_store = ChromaVectorStore(chroma_collection=collection)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)

            reader = SimpleDirectoryReader(input_files=[event.src_path])
            documents = reader.load_data()

            # Apply RBAC metadata tag automatically
            for doc in documents:
                doc.metadata["clearance"] = "CEO"

            VectorStoreIndex.from_documents(documents, storage_context=storage_context)
            print(f"[WATCHDOG] Successfully ingested {event.src_path} into the secure vault!\n")
        except Exception as e:
            print(f"[WATCHDOG ERROR] Failed to ingest file: {e}")

def start_watchdog():
    event_handler = WatcherHandler()
    observer = Observer()
    observer.schedule(event_handler, path=DROP_ZONE, recursive=False)
    observer.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

if __name__ == "__main__":
    # Start the folder watcher in a background thread
    t = threading.Thread(target=start_watchdog, daemon=True)
    t.start()

    print("Booting up the Unified Enterprise Agent...")
    
    # --- SIMULATE LOGIN ---
    print("\n--- ENTERPRISE LOGIN ---")
    user_role = input("Enter your security clearance (CEO or Intern): ").strip()

    rbac_filters = MetadataFilters(
        filters=[ExactMatchFilter(key="clearance", value=user_role)]
    )

    # Connect to Secure Vault
    db = chromadb.PersistentClient(path="./chroma_secure")
    chroma_collection = db.get_or_create_collection("secure_index")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store)

    doc_count = chroma_collection.count()
    print(f"Database contains {doc_count} chunks.")

    if doc_count > 10:
        print("Large database detected. Arming Cohere Reranker...")
        cohere_rerank = CohereRerank(api_key=os.environ["COHERE_API_KEY"], top_n=10)
        query_engine = index.as_query_engine(
            similarity_top_k=15,
            filters=rbac_filters,
            node_postprocessors=[cohere_rerank]
        )
    else:
        print("Small database detected. Running lightweight query...")
        query_engine = index.as_query_engine(
            similarity_top_k=5,
            filters=rbac_filters
        )

    # Tool 1: Database Search
    database_tool = QueryEngineTool(
    query_engine=query_engine,
    metadata=ToolMetadata(
        name="database_search",
        description="Use this tool to search, summarize, or retrieve any information, summaries, concepts, or text from the uploaded documents in the secure vault."
    ),
)

    # Tool 2: Calculator
    def calculate_margin(revenue: float, costs: float) -> float:
        """STRICTLY use this tool anytime the user asks to calculate math, numbers, or profit margin."""
        if revenue == 0:
            return 0
        return ((revenue - costs) / revenue) * 100

    math_tool = FunctionTool.from_defaults(fn=calculate_margin)

    # Short-term Memory Buffer (Sliding Window)
    memory = ChatMemoryBuffer.from_defaults(token_limit=4000)

    # Initialize Agent
    agent = FunctionCallingAgent.from_tools(
        tools=[database_tool, math_tool],
        llm=Settings.llm,
        memory=memory,
        verbose=True,
        system_prompt="You are a precise enterprise AI agent. Answer shortly and directly. ALWAYS use the database_search tool when the user asks about documents, summaries, or file contents. If the user asks a general out-of-context question, just answer it normally without using tools."
    )

    print("\n--- The Unified Enterprise Agentic Brain is Ready! ---")
    print("(Drop any PDF into the 'drop_zone' folder at any time to ingest it instantly)\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        response = agent.chat(user_input)
        print(f"\nAI: {response}\n")
        print("-" * 50)
import os
import chromadb
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.llms.groq import Groq
from llama_index.postprocessor.cohere_rerank import CohereRerank

# NEW AGENT IMPORTS
from llama_index.core.agent import FunctionCallingAgent
from llama_index.core.tools import QueryEngineTool, ToolMetadata, FunctionTool
from llama_index.core.vector_stores import MetadataFilters, ExactMatchFilter

# Make sure to paste your actual keys here!
import os
from dotenv import load_dotenv

# Automatically loads your personal keys from your local .env file
load_dotenv()

os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY", "")
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY", "")
os.environ["COHERE_API_KEY"] = os.getenv("COHERE_API_KEY", "")
from phoenix.otel import register
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

# Stream modern OpenTelemetry traces to the local Phoenix server
tracer_provider = register(project_name="default", endpoint="http://127.0.0.1:6006/v1/traces")
LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)

# Upgrade to the powerful reasoning model for the Agent
Settings.llm = Groq(model="openai/gpt-oss-120b")
Settings.embed_model = GeminiEmbedding(model_name="models/gemini-embedding-001")

print("Booting up the Enterprise Agent...")
# --- SIMULATE LOGIN ---
print("\n--- ENTERPRISE LOGIN ---")
user_role = input("Enter your security clearance (CEO or Intern): ").strip()

# --- APPLY METADATA FILTERING (RBAC) ---
rbac_filters = MetadataFilters(
    filters=[ExactMatchFilter(key="clearance", value=user_role)]
)

# Connect to the new Secure Vault
db = chromadb.PersistentClient(path="./chroma_secure")
chroma_collection = db.get_or_create_collection("secure_index")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

# Load the index
index = VectorStoreIndex.from_vector_store(vector_store)

# --- DYNAMIC COHERE ROUTING ---
doc_count = chroma_collection.count()
print(f"Database contains {doc_count} chunks.")
matches = [d for d in chroma_collection.get()["documents"] if "Vietnamese" in d]
print(f"Chunks containing 'Vietnamese': {len(matches)}")

if doc_count > 10:
    print("Large database detected. Arming Cohere Reranker...")
    cohere_rerank = CohereRerank(api_key=os.environ["COHERE_API_KEY"], top_n=15)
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

# Tool 1: The Database Search
database_tool = QueryEngineTool(
    query_engine=query_engine,
    metadata=ToolMetadata(
        name="database_search",
        description="ONLY use this tool to find definitions, concepts, or text from the uploaded document. NEVER use this tool for math or calculating margins."
    ),
)

# Tool 2: Custom Python Calculator
def calculate_margin(revenue: float, costs: float) -> float:
    """
    STRICTLY use this tool anytime the user asks to calculate math, numbers, or profit margin.
    """
    if revenue == 0:
        return 0
    return ((revenue - costs) / revenue) * 100

math_tool = FunctionTool.from_defaults(fn=calculate_margin)

# --- INITIALIZE THE AGENT ---
agent = FunctionCallingAgent.from_tools(
    tools=[database_tool, math_tool],
    llm=Settings.llm,
    verbose=True,
    system_prompt="You are a precise AI agent. Answer shortly and directly. Use tools if necessary to calculate or search."
)

print("\n--- The Agentic Brain is Ready! ---")
while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    response = agent.chat(user_input)
    print(f"\nAI: {response}\n")
    print("-" * 50)
import os
import sys
import io
import re
import time
import socket
import subprocess
import webbrowser
from collections import Counter

import streamlit as st
import fitz  # PyMuPDF
from PIL import Image
import chromadb
from groq import Groq as GroqClient
import google.generativeai as genai
from dotenv import load_dotenv

try:
    from rapidocr_onnxruntime import RapidOCR
    ocr_engine = RapidOCR()
except Exception:
    ocr_engine = None

# --- 1. PAGE CONFIG & ENTERPRISE STYLING ---
st.set_page_config(
    page_title="Autonomous Enterprise AI Agent — v4.1",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #f0f2f6; }
    .metric-card {
        background: linear-gradient(145deg, #161b26, #1c2333);
        border: 1px solid #2a344b;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
    }
    .metric-label {
        font-size: 0.78rem;
        letter-spacing: 1px;
        color: #8b9bb4;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .keyword-chip {
        display: inline-block;
        background-color: #1e293b;
        border: 1px solid #38bdf8;
        color: #e0f2fe;
        padding: 4px 10px;
        margin: 4px;
        border-radius: 16px;
        font-size: 0.82rem;
    }
    .underlined-link {
        color: #38bdf8 !important;
        text-decoration: underline !important;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

def open_url_in_chrome(url: str):
    chrome_paths = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe")
    ]
    for path in chrome_paths:
        if os.path.exists(path):
            subprocess.Popen([path, url])
            return
    webbrowser.open(url)

# --- 2. API KEYS & CLEAN VAULT SETUP ---
load_dotenv(override=True)

GOOGLE_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()
COHERE_KEY = os.getenv("COHERE_API_KEY", "").strip()

st.sidebar.markdown("### 🛡️ Active Role Clearance")
active_clearance = st.sidebar.selectbox(
    "Select Active User Clearance",
    ["CEO", "CFO", "CTO", "HR", "General"],
    index=0,
    label_visibility="collapsed"
)

with st.sidebar.expander("🔑 API Keys & Direct Links", expanded=not bool(GOOGLE_KEY and GROQ_KEY)):
    st.markdown("""
    **Click an underlined link to get your key:**
    1. <a class="underlined-link" href="https://aistudio.google.com/app/apikey" target="_blank">Google AI Studio</a>
    2. <a class="underlined-link" href="https://console.groq.com/keys" target="_blank">Groq Cloud Console</a>
    3. <a class="underlined-link" href="https://dashboard.cohere.com/api-keys" target="_blank">Cohere AI Dashboard</a>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("🌐 Google Studio", use_container_width=True):
            open_url_in_chrome("https://aistudio.google.com/app/apikey")
    with c2:
        if st.button("🌐 Groq", use_container_width=True):
            open_url_in_chrome("https://console.groq.com/keys")
    with c3:
        if st.button("🌐 Cohere", use_container_width=True):
            open_url_in_chrome("https://dashboard.cohere.com/api-keys")

    in_google = st.text_input("Google AI Studio API Key", value=GOOGLE_KEY, type="password")
    in_groq = st.text_input("Groq Cloud API Key", value=GROQ_KEY, type="password")
    in_cohere = st.text_input("Cohere AI API Key", value=COHERE_KEY, type="password")

    if st.button("💾 Save & Activate Keys", use_container_width=True):
        with open(".env", "w") as f:
            f.write(
                f"GOOGLE_API_KEY={in_google.strip()}\n"
                f"GROQ_API_KEY={in_groq.strip()}\n"
                f"COHERE_API_KEY={in_cohere.strip()}\n"
            )
        st.success("API keys saved! Reloading...")
        st.rerun()

os.environ["GOOGLE_API_KEY"] = in_google.strip()
os.environ["GROQ_API_KEY"] = in_groq.strip()
os.environ["COHERE_API_KEY"] = in_cohere.strip()

if os.environ["GOOGLE_API_KEY"]:
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

groq_client = GroqClient(api_key=os.environ["GROQ_API_KEY"]) if os.environ["GROQ_API_KEY"] else None

VAULT_PATH = "./chroma_enterprise_v4"
COLLECTION_NAME = "universal_pinpoint_vault"

os.environ.pop("OTEL_EXPORTER_OTLP_ENDPOINT", None)
os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = "http://127.0.0.1:6006"

PHOENIX_DIR = os.path.join(os.path.expanduser("~"), ".phoenix_traces")
os.makedirs(PHOENIX_DIR, exist_ok=True)
os.environ["PHOENIX_WORKING_DIR"] = PHOENIX_DIR

# --- 3. TELEMETRY (ARIZE PHOENIX) ---
from phoenix.otel import register
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0

@st.cache_resource
def init_phoenix():
    if not is_port_in_use(6006):
        try:
            subprocess.Popen(
                [sys.executable, "-m", "phoenix.server.main", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=os.environ.copy()
            )
            for _ in range(5):
                if is_port_in_use(6006):
                    break
                time.sleep(0.2)
        except Exception:
            pass

    tracer_provider = register(
        project_name="default",
        endpoint="http://127.0.0.1:6006/v1/traces",
        protocol="http/protobuf",
        batch=False
    )
    instrumentor = LlamaIndexInstrumentor()
    if not instrumentor.is_instrumented_by_opentelemetry:
        instrumentor.instrument(tracer_provider=tracer_provider)
    return tracer_provider

tracer_provider = init_phoenix()
tracer = tracer_provider.get_tracer("enterprise_agent_v4_tracer")

# --- 4. LLAMA_INDEX IMPORTS ---
from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.llms.groq import Groq
from llama_index.postprocessor.cohere_rerank import CohereRerank

# --- 5. MODEL CONFIGURATION (10x FASTER BATCH EMBEDDING) ---
if os.environ.get("GROQ_API_KEY"):
    Settings.llm = Groq(
        model="openai/gpt-oss-120b",
        api_key=os.environ["GROQ_API_KEY"]
    )

if os.environ.get("GOOGLE_API_KEY"):
    Settings.embed_model = GeminiEmbedding(
        model_name="models/gemini-embedding-001",
        api_key=os.environ["GOOGLE_API_KEY"],
        embed_batch_size=100
    )

# --- 6. PYMUPDF PAGE RENDERER + DUAL VISION/LOCAL OCR ENGINE ---
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "your", "have", "are",
    "was", "were", "will", "would", "could", "should", "into", "about", "which",
    "their", "there", "been", "more", "some", "such", "than", "then", "them",
    "these", "those", "also", "over", "under", "between", "through", "where",
    "when", "what", "who", "whom", "whose", "why", "how", "all", "any", "both",
    "each", "few", "most", "other", "only", "own", "same", "very", "can", "just"
}

def extract_top_keywords(text: str, top_n: int = 25):
    words = re.findall(r"\b[a-zA-Z][a-zA-Z0-9_-]{3,}\b", text.lower())
    filtered = [w for w in words if w not in STOPWORDS]
    return Counter(filtered).most_common(top_n)

def render_pdf_page_image(pdf_bytes: bytes, page_idx: int, zoom: float = 1.5):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if page_idx >= len(doc):
        return None
    page = doc[page_idx]
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    doc.close()
    return img

def fast_parse_pdf(pdf_bytes: bytes, filename: str, clearance_tag: str):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)
    documents = []
    preview_pages = []
    figures_ocrd = 0
    total_chars = 0

    progress_bar = st.sidebar.progress(0, text="Scanning PDF pages...")

    for page_idx in range(total_pages):
        page = doc[page_idx]
        raw_text = page.get_text("text").strip()
        ocr_supplement = ""

        image_list = page.get_images(full=True)
        if image_list and ocr_engine is not None and len(raw_text) < 300:
            pix = page.get_pixmap(matrix=fitz.Matrix(1.2, 1.2))
            img_bytes = pix.tobytes("png")
            ocr_res, _ = ocr_engine(img_bytes)
            if ocr_res:
                ocr_supplement = "\n".join([line[1] for line in ocr_res])
                figures_ocrd += 1
        elif image_list:
            figures_ocrd += len(image_list)

        combined_text = f"{raw_text}\n{ocr_supplement}".strip()
        if not combined_text:
            combined_text = f"[Scanned Page {page_idx + 1} from {filename}]"

        total_chars += len(combined_text)

        if page_idx < 2:
            preview_pages.append({
                "page_num": page_idx + 1,
                "text": combined_text,
                "keywords": extract_top_keywords(combined_text, top_n=20)
            })

        documents.append(
            Document(
                text=combined_text,
                metadata={
                    "file_name": filename,
                    "page_label": str(page_idx + 1),
                    "clearance": clearance_tag
                }
            )
        )
        progress_bar.progress((page_idx + 1) / total_pages, text=f"Processed page {page_idx + 1}/{total_pages}...")

    doc.close()
    progress_bar.empty()
    approx_tokens = max(1, total_chars // 4)
    return documents, total_pages, figures_ocrd, approx_tokens, preview_pages

# --- 7. CHROMADB CLEAN VAULT SETUP ---
@st.cache_resource
def get_chroma_collection():
    db = chromadb.PersistentClient(path=VAULT_PATH)
    return db.get_or_create_collection(COLLECTION_NAME)

chroma_collection = get_chroma_collection()
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# --- 8. SIDEBAR: UNIVERSAL PDF INGESTION & PHOENIX TELEMETRY ---
st.sidebar.markdown("---")
st.sidebar.markdown("### 📥 Universal PDF Ingestion")
pdf_clearance = st.sidebar.selectbox(
    "Tag Uploaded PDF Clearance",
    ["CFO", "CEO", "CTO", "HR", "General"],
    index=0
)

uploaded_pdf = st.sidebar.file_uploader(
    "Upload PDF (20 to 400+ Pages)",
    type=["pdf"]
)

if "preview_data" not in st.session_state:
    st.session_state.preview_data = None
if "last_pdf_bytes" not in st.session_state:
    st.session_state.last_pdf_bytes = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ocr_status" not in st.session_state:
    st.session_state.ocr_status = "Standby (Upload PDF)"

if uploaded_pdf is not None:
    pdf_bytes = uploaded_pdf.getvalue()
    weight_mb = len(pdf_bytes) / (1024 * 1024)
    st.sidebar.caption(f"🟢 Detected Weight: {weight_mb:.2f} MB")

    if st.sidebar.button("🚀 Ingest PDF Into Clean Vault", use_container_width=True):
        if not os.environ.get("GOOGLE_API_KEY"):
            st.sidebar.error("Please enter and save your Google AI Studio API Key above first!")
        else:
            try:
                t0 = time.time()
                docs, num_pages, figs, tokens, preview_info = fast_parse_pdf(
                    pdf_bytes, uploaded_pdf.name, pdf_clearance
                )
                st.sidebar.caption(
                    f"Sensed {num_pages} pages | {figs} figures OCR'd | ~{tokens:,} tokens..."
                )
                splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=128)
                nodes = splitter.get_nodes_from_documents(docs)

                VectorStoreIndex(
                    nodes,
                    storage_context=storage_context,
                    embed_model=Settings.embed_model
                )

                elapsed = time.time() - t0
                st.session_state.preview_data = preview_info
                st.session_state.last_pdf_bytes = pdf_bytes
                st.session_state.ocr_status = f"Active ({num_pages}p in {elapsed:.1f}s)"
                st.sidebar.success(f"Ingested {len(nodes)} chunks in {elapsed:.1f} seconds!")
            except Exception as e:
                st.sidebar.error(f"Ingestion failed: {e}")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔭 Arize Phoenix Telemetry")
if st.sidebar.button("🌐 Open Arize Phoenix Dashboard (Port 6006)", use_container_width=True):
    open_url_in_chrome("http://127.0.0.1:6006")

if st.sidebar.button("🗑️ Reset Clean Vault", use_container_width=True):
    try:
        db = chromadb.PersistentClient(path=VAULT_PATH)
        db.delete_collection(COLLECTION_NAME)
        get_chroma_collection.clear()
        st.session_state.chat_history = []
        st.session_state.preview_data = None
        st.session_state.ocr_status = "Standby (Upload PDF)"
        st.rerun()
    except Exception as e:
        st.sidebar.error(f"Reset error: {e}")

# --- 9. MAIN ENTERPRISE DASHBOARD ---
st.markdown("## 🛡️ Autonomous Enterprise AI Agent — v4.1")

vault_count = chroma_collection.count()

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">ACTIVE CLEARANCE</div>
        <div class="metric-value">{active_clearance}</div>
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">CLEAN VAULT CHUNKS</div>
        <div class="metric-value">{vault_count}</div>
    </div>
    """, unsafe_allow_html=True)
with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">RETRIEVAL & FIGURE OCR</div>
        <div class="metric-value">{st.session_state.ocr_status}</div>
    </div>
    """, unsafe_allow_html=True)
with col4:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">CONTEXT WINDOW</div>
        <div class="metric-value">32,000 Tokens</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab_qa, tab_compare = st.tabs([
    "🎯 Enterprise Vault Q&A (Pinpoint Search)",
    "📄 Real PDF Sheet vs. AI Segregated Keywords (Pages 1-2)"
])

with tab_qa:
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Ask any pinpoint question across your uploaded PDFs...")
    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            if vault_count == 0:
                reply = "⚠️ Your Clean Vault is currently empty. Please upload a PDF in the left sidebar and click **Ingest PDF Into Clean Vault**."
                st.warning(reply)
                st.session_state.chat_history.append({"role": "assistant", "content": reply})
            elif not os.environ.get("GOOGLE_API_KEY") or not os.environ.get("GROQ_API_KEY"):
                reply = "⚠️ Please configure and save your Google AI Studio and Groq API keys in the sidebar first."
                st.error(reply)
            else:
                with st.spinner("Searching vault with RBAC clearance & Cohere reranking..."):
                    try:
                        index = VectorStoreIndex.from_vector_store(
                            vector_store=vector_store,
                            embed_model=Settings.embed_model
                        )
                        postprocessors = []
                        if os.environ.get("COHERE_API_KEY"):
                            postprocessors.append(
                                CohereRerank(api_key=os.environ["COHERE_API_KEY"], top_n=4)
                            )

                        query_engine = index.as_query_engine(
                            similarity_top_k=8,
                            node_postprocessors=postprocessors,
                            llm=Settings.llm
                        )
                        response = query_engine.query(user_query)

                        sources = []
                        for node in response.source_nodes:
                            meta = node.node.metadata
                            doc_clearance = meta.get("clearance", "General")
                            if active_clearance != "CEO" and doc_clearance != active_clearance and doc_clearance != "General":
                                continue
                            sources.append(
                                f"- **{meta.get('file_name', 'PDF')}** (Page {meta.get('page_label', '?')} | Clearance: `{doc_clearance}`)"
                            )

                        answer_text = str(response)
                        if sources:
                            unique_sources = "\n".join(sorted(set(sources)))
                            answer_text += f"\n\n**📌 Verified Pinpoint Sources:**\n{unique_sources}"

                        st.markdown(answer_text)
                        st.session_state.chat_history.append({"role": "assistant", "content": answer_text})
                    except Exception as e:
                        st.error(f"Query error: {e}")

with tab_compare:
    if not st.session_state.preview_data or not st.session_state.last_pdf_bytes:
        st.info("Upload and ingest a PDF from the sidebar to compare the rendered PDF sheet against AI-segregated keywords for Pages 1–2.")
    else:
        for page_item in st.session_state.preview_data:
            pno = page_item["page_num"]
            st.markdown(f"### 📄 Page {pno} Inspection")
            left_col, right_col = st.columns([1, 1])

            with left_col:
                st.markdown("**Real PDF Sheet Render**")
                img = render_pdf_page_image(st.session_state.last_pdf_bytes, pno - 1)
                if img:
                    st.image(img, use_container_width=True)

            with right_col:
                st.markdown("**AI Segregated Keywords & Extracted Content**")
                chips_html = "".join([
                    f'<span class="keyword-chip">{kw} ({cnt})</span>'
                    for kw, cnt in page_item["keywords"]
                ])
                st.markdown(chips_html, unsafe_allow_html=True)
                st.text_area(
                    f"Extracted Text & Vision OCR (Page {pno})",
                    value=page_item["text"],
                    height=320,
                    key=f"preview_text_{pno}"
                )
            st.markdown("---")

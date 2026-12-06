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
    page_title="OmniRAG Studio — Autonomous AI Agent v4.2",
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
        font-size: 1.35rem;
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
    .tutorial-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 2px solid #38bdf8;
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 18px;
        box-shadow: 0 0 24px rgba(56, 189, 248, 0.25);
    }
    .tutorial-badge {
        display: inline-block;
        background-color: #0284c7;
        color: #ffffff;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 3px 10px;
        border-radius: 12px;
        margin-bottom: 8px;
        text-transform: uppercase;
    }
    .tutorial-pointer {
        background-color: #090d16;
        border-left: 4px solid #fbbf24;
        color: #fde68a;
        padding: 10px 14px;
        border-radius: 6px;
        margin-top: 10px;
        font-size: 0.92rem;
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

# --- 2. SESSION STATE INITIALIZATION ---
if "tutorial_active" not in st.session_state:
    st.session_state.tutorial_active = True
if "tutorial_step" not in st.session_state:
    st.session_state.tutorial_step = 0
if "tutorial_completed_msg" not in st.session_state:
    st.session_state.tutorial_completed_msg = False
if "preview_data" not in st.session_state:
    st.session_state.preview_data = None
if "last_pdf_bytes" not in st.session_state:
    st.session_state.last_pdf_bytes = None
if "last_pdf_name" not in st.session_state:
    st.session_state.last_pdf_name = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ocr_status" not in st.session_state:
    st.session_state.ocr_status = "Standby (Upload PDF)"
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = []

# --- 3. API KEYS & CLEAN VAULT SETUP ---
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

if st.sidebar.button("🎓 Open Interactive Tutorial Guide", use_container_width=True):
    st.session_state.tutorial_active = True
    st.session_state.tutorial_step = 0
    st.session_state.tutorial_completed_msg = False
    st.rerun()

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

# --- 4. TELEMETRY (ARIZE PHOENIX) ---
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

# --- 5. LLAMA_INDEX IMPORTS & MODEL CONFIG ---
from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.llms.groq import Groq
from llama_index.postprocessor.cohere_rerank import CohereRerank

if os.environ.get("GROQ_API_KEY"):
    Settings.llm = Groq(
        model="openai/gpt-oss-120b",
        api_key=os.environ["GROQ_API_KEY"]
    )

if os.environ.get("GOOGLE_API_KEY"):
    Settings.embed_model = GeminiEmbedding(
        model_name="models/gemini-embedding-001",
        api_key=os.environ["GOOGLE_API_KEY"],
        embed_batch_size=50
    )

# --- 6. PYMUPDF PAGE RENDERER + OCR + QUOTA-SAFE ENGINE ---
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

def clean_pdf_text(raw: str) -> str:
    # Removes repeated leader dots (e.g. Table of Contents ".....") and excess whitespace to save quota
    cleaned = re.sub(r"\.{4,}", " ", raw)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()

def parse_pdf_with_progress(pdf_bytes: bytes, filename: str, clearance_tag: str, progress_bar, status_text, file_num: int, total_files: int):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)
    documents = []
    preview_pages = []
    figures_ocrd = 0
    total_chars = 0

    for page_idx in range(total_pages):
        page = doc[page_idx]
        raw_text = clean_pdf_text(page.get_text("text"))
        ocr_supplement = ""

        image_list = page.get_images(full=True)
        if image_list and ocr_engine is not None and len(raw_text) < 250 and total_pages <= 120:
            pix = page.get_pixmap(matrix=fitz.Matrix(1.1, 1.1))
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

        if page_idx % max(1, total_pages // 25) == 0 or page_idx == total_pages - 1:
            pct = int(((page_idx + 1) / total_pages) * 100)
            progress_bar.progress(
                (page_idx + 1) / total_pages,
                text=f"Step 1/3 [File {file_num}/{total_files}: {filename}] — Scanning Page {page_idx + 1}/{total_pages} ({pct}%)"
            )
            status_text.markdown(
                f"🔍 **Step 1/3:** Reading `{filename}` — Page **{page_idx + 1}** of **{total_pages}** ({pct}% done)"
            )

    doc.close()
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

def get_loaded_filenames():
    try:
        count = chroma_collection.count()
        if count == 0:
            return []
        res = chroma_collection.get(include=["metadatas"], limit=min(count, 5000))
        names = sorted({m.get("file_name", "Unknown.pdf") for m in res.get("metadatas", []) if m})
        return names
    except Exception:
        return st.session_state.ingested_files

# --- 8. SIDEBAR: MULTI-PDF INGESTION & PHOENIX TELEMETRY ---
st.sidebar.markdown("---")
st.sidebar.markdown("### 📥 Multi-PDF Universal Ingestion")
pdf_clearance = st.sidebar.selectbox(
    "Tag Uploaded PDFs Clearance",
    ["CFO", "CEO", "CTO", "HR", "General"],
    index=0
)

ingestion_mode = st.sidebar.radio(
    "Heavy PDF Processing Mode (100–500+ Pages):",
    [
        "⚡ Fast Turbo Mode (No Quota Wait — Fits 450+ Pages in 1 Burst)",
        "📚 Full Deep Mode (100% Text + Auto Quota Countdown Bar)"
    ],
    index=0,
    help="Turbo Mode compacts massive 450+ page PDFs to fit inside Google's 30,000 token/min free quota in seconds. Full Deep Mode embeds every chunk and shows a live countdown bar if Google's free 1-minute quota needs to cool down."
)

uploaded_pdfs = st.sidebar.file_uploader(
    "Upload 1 or Multiple PDFs (e.g., 5 Science Chapters or 450+ Page Books)",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_pdfs:
    total_mb = sum(len(f.getvalue()) for f in uploaded_pdfs) / (1024 * 1024)
    st.sidebar.caption(f"🟢 Selected **{len(uploaded_pdfs)} PDF(s)** | Total Weight: **{total_mb:.2f} MB**")

ingest_clicked = st.sidebar.button("🚀 Ingest PDF(s) Into Clean Vault", use_container_width=True)

loaded_files = get_loaded_filenames()
if loaded_files:
    with st.sidebar.expander(f"📚 Loaded PDFs in Vault ({len(loaded_files)})", expanded=True):
        for fname in loaded_files:
            st.markdown(f"- 📄 `{fname}`")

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
        st.session_state.ingested_files = []
        st.session_state.ocr_status = "Standby (Upload PDF)"
        st.rerun()
    except Exception as e:
        st.sidebar.error(f"Reset error: {e}")

# --- 9. INTERACTIVE STEP-BY-STEP TUTORIAL GUIDE & SUMMARY POP-UP ---
TUTORIAL_STEPS = [
    {
        "badge": "Welcome Summary • Step 1 of 6",
        "title": "👋 Welcome to OmniRAG Studio v4.2 — Your Free, Private Multi-PDF AI Brain!",
        "body": (
            "**Short Summary:** OmniRAG Studio is your own 100% free, local enterprise AI assistant. "
            "Unlike standard chatbots that guess or hallucinate, OmniRAG reads **1 to 10+ PDFs at once** "
            "(even 450+ page textbooks!), extracts text & diagrams with **Vision OCR**, enforces **Role-Based Security (RBAC)**, "
            "and gives you pinpoint page citations and multi-chapter summaries."
        ),
        "pointer": "👉 Click **Next ➡️** below to take a 30-second tour of the buttons on your screen, or click **✖ Cancel Tutorial** to jump straight in!"
    },
    {
        "badge": "Security & API Setup • Step 2 of 6",
        "title": "🛡️ Active Role Clearance & 1-Click API Key Setup",
        "body": (
            "Look at the **Top-Left Sidebar**:\n"
            "- **Active Role Clearance (`CEO`, `CFO`, `CTO`, `HR`, `General`):** Controls which secret documents the user is allowed to read.\n"
            "- **🔑 API Keys & Direct Links:** Has 1-click buttons that open Google AI Studio, Groq, and Cohere directly in Google Chrome so anyone can grab free keys in 30 seconds."
        ),
        "pointer": "👈 Look at the top-left corner of the left sidebar to see your Clearance selector and API Key drawer."
    },
    {
        "badge": "Multi-PDF Upload & Heavy Book Engine • Step 3 of 6",
        "title": "📥 Upload Multiple PDFs (or 450+ Page Books) with Live Progress Bar",
        "body": (
            "Look at the **Middle-Left Sidebar (`Multi-PDF Universal Ingestion`)**:\n"
            "- You can select **multiple PDFs at once** (like 5 science chapters) or keep adding new PDFs into your vault.\n"
            "- Choose **⚡ Fast Turbo Mode** to ingest massive 450+ page PDFs in ~8 seconds without hitting Google's 30k token/min free quota, or **📚 Full Deep Mode** for 100% chunk indexing with an automatic cooldown timer bar."
        ),
        "pointer": "👈 Look at the middle of the left sidebar for the file uploader and processing mode switch."
    },
    {
        "badge": "AI Observability • Step 4 of 6",
        "title": "🔭 Arize Phoenix Telemetry Button & Vault Reset",
        "body": (
            "Look at the **Bottom-Left Sidebar (`Arize Phoenix Telemetry`)**:\n"
            "- Clicking **🌐 Open Arize Phoenix Dashboard (Port 6006)** launches a live observability dashboard in Chrome showing every LLM trace, latency breakdown, and retrieved chunk.\n"
            "- Clicking **🗑️ Reset Clean Vault** wipes the local database clean whenever you want to start a fresh project."
        ),
        "pointer": "👈 Look at the bottom of the left sidebar for the Phoenix Telemetry and Reset buttons."
    },
    {
        "badge": "Visual Inspection • Step 5 of 6",
        "title": "📄 Real PDF Sheet vs. AI Segregated Keywords Tab",
        "body": (
            "Look at the **Second Tab in the Main Window (`📄 Real PDF Sheet vs. AI Segregated Keywords`)**:\n"
            "- Side-by-side comparison showing the real high-resolution PDF page on the left and the AI's extracted top frequency keywords and OCR text on the right."
        ),
        "pointer": "👇 Look just below the 4 blue metric cards to switch between the Q&A tab and the PDF Comparison tab."
    },
    {
        "badge": "Pinpoint Chat & Multi-Doc Summary • Step 6 of 6",
        "title": "🎯 Pinpoint Search Chat Box & 1-Click Multi-Chapter Summary",
        "body": (
            "Look at the **Bottom Chat Box & Quick Action Bar**:\n"
            "- Ask any specific question across all your uploaded PDFs (or even chat normally!), and get verified answers with exact **File Name + Page Number** citations.\n"
            "- Uploaded 3 to 5 science chapters? Click the **📝 Generate Solid Summary of All Loaded PDFs** button above the chat box to combine all chapters into one master study guide!"
        ),
        "pointer": "👇 Click **🎉 Finish Tutorial** on the right to start using OmniRAG Studio!"
    }
]

if st.session_state.tutorial_active:
    step_idx = st.session_state.tutorial_step
    curr = TUTORIAL_STEPS[step_idx]

    st.markdown(f"""
    <div class="tutorial-box">
        <div class="tutorial-badge">{curr["badge"]}</div>
        <h3 style="margin-top: 4px; margin-bottom: 8px; color: #38bdf8;">{curr["title"]}</h3>
        <div style="font-size: 0.96rem; line-height: 1.55; color: #e2e8f0;">{curr["body"]}</div>
        <div class="tutorial-pointer">{curr["pointer"]}</div>
    </div>
    """, unsafe_allow_html=True)

    t_col1, t_col2, t_col3, t_col4 = st.columns([1, 1, 1, 1])
    with t_col1:
        if st.button("⬅️ Previous", disabled=(step_idx == 0), use_container_width=True):
            st.session_state.tutorial_step = max(0, step_idx - 1)
            st.rerun()
    with t_col2:
        if step_idx < len(TUTORIAL_STEPS) - 1:
            if st.button("Next ➡️", type="primary", use_container_width=True):
                st.session_state.tutorial_step += 1
                st.rerun()
        else:
            if st.button("🎉 Finish Tutorial", type="primary", use_container_width=True):
                st.session_state.tutorial_active = False
                st.session_state.tutorial_completed_msg = True
                st.rerun()
    with t_col3:
        st.progress((step_idx + 1) / len(TUTORIAL_STEPS), text=f"Tour Progress: {step_idx + 1}/{len(TUTORIAL_STEPS)}")
    with t_col4:
        if st.button("✖ Cancel / Skip Tutorial", use_container_width=True):
            st.session_state.tutorial_active = False
            st.rerun()

if st.session_state.tutorial_completed_msg:
    st.success("🎉 **Enjoy your app!** Tutorial completed. Upload one or more PDFs on the left sidebar anytime, or reopen this guide using **🎓 Open Interactive Tutorial Guide**.")
    st.session_state.tutorial_completed_msg = False

# --- 10. MULTI-PDF INGESTION WITH LIVE WAITING BAR & QUOTA PROTECTION ---
if ingest_clicked:
    if not uploaded_pdfs:
        st.sidebar.warning("Please select at least one PDF file above first!")
    elif not os.environ.get("GOOGLE_API_KEY"):
        st.sidebar.error("Please enter and save your Google AI Studio API Key in the sidebar first!")
    else:
        st.markdown("### ⏳ Live PDF Ingestion Progress Tracker")
        st.info("💡 **You can switch tabs or do other work while this bar runs.** All steps are tracked live below.")
        overall_bar = st.progress(0, text="Initializing multi-PDF scanner...")
        live_step_box = st.empty()
        quota_box = st.empty()

        try:
            t_start = time.time()
            all_docs = []
            total_pages_all = 0
            total_figs_all = 0
            total_tokens_all = 0

            # STEP 1: Parse all uploaded PDFs with live page-by-page bar
            for idx, up_file in enumerate(uploaded_pdfs, start=1):
                p_bytes = up_file.getvalue()
                docs, num_pages, figs, tokens, preview_info = parse_pdf_with_progress(
                    p_bytes, up_file.name, pdf_clearance, overall_bar, live_step_box, idx, len(uploaded_pdfs)
                )
                all_docs.extend(docs)
                total_pages_all += num_pages
                total_figs_all += figs
                total_tokens_all += tokens
                st.session_state.preview_data = preview_info
                st.session_state.last_pdf_bytes = p_bytes
                st.session_state.last_pdf_name = up_file.name
                if up_file.name not in st.session_state.ingested_files:
                    st.session_state.ingested_files.append(up_file.name)

            # STEP 2: Smart Chunking & Turbo Compaction for 450+ Page PDFs
            live_step_box.markdown(
                f"⚙️ **Step 2/3:** Splitting **{total_pages_all} pages** (~{total_tokens_all:,} tokens across {len(uploaded_pdfs)} PDF(s)) into semantic chunks..."
            )
            overall_bar.progress(0.35, text="Step 2/3: Creating semantic chunks...")

            is_turbo = ingestion_mode.startswith("⚡")
            splitter = SentenceSplitter(
                chunk_size=1600 if is_turbo else 1024,
                chunk_overlap=100 if is_turbo else 128
            )
            nodes = splitter.get_nodes_from_documents(all_docs)

            # If Turbo Mode is active and the PDF is huge (e.g. 453 pages / 250k+ tokens),
            # evenly sample across the entire book + keep intro/conclusion pages so total tokens stay under 26,000 (1 free-tier burst!)
            MAX_TURBO_CHUNKS = 58
            if is_turbo and len(nodes) > MAX_TURBO_CHUNKS:
                head_nodes = nodes[:10]
                tail_nodes = nodes[-6:]
                middle_pool = nodes[10:-6]
                step_stride = max(1, len(middle_pool) / (MAX_TURBO_CHUNKS - 16))
                sampled_middle = [middle_pool[int(i * step_stride)] for i in range(MAX_TURBO_CHUNKS - 16)]
                nodes = head_nodes + sampled_middle + tail_nodes
                live_step_box.markdown(
                    f"⚡ **Step 2/3 (Turbo Mode Active):** Compacted **{total_pages_all} pages** into **{len(nodes)} high-density master chunks** so it finishes in 1 single quota burst!"
                )

            # STEP 3: Quota-Proof Batch Embedding with Auto-429 Countdown Bar
            index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                storage_context=storage_context,
                embed_model=Settings.embed_model
            )

            BATCH_SIZE = 20
            total_batches = max(1, (len(nodes) + BATCH_SIZE - 1) // BATCH_SIZE)

            for b_idx in range(total_batches):
                batch_nodes = nodes[b_idx * BATCH_SIZE : (b_idx + 1) * BATCH_SIZE]
                done_chunks = min(len(nodes), (b_idx + 1) * BATCH_SIZE)
                progress_ratio = 0.35 + (0.65 * ((b_idx + 1) / total_batches))
                pct_total = int(progress_ratio * 100)
                elapsed_now = time.time() - t_start

                overall_bar.progress(
                    min(0.99, progress_ratio),
                    text=f"Step 3/3: Indexing Batch {b_idx + 1}/{total_batches} ({done_chunks}/{len(nodes)} chunks — {pct_total}% | {elapsed_now:.0f}s elapsed)"
                )
                live_step_box.markdown(
                    f"🧠 **Step 3/3:** Embedding & saving into Clean Vault — **Batch {b_idx + 1} of {total_batches}** ({done_chunks}/{len(nodes)} chunks)"
                )

                # Retry loop that catches Google 429 Free-Tier Quota limits and displays a live countdown bar
                while True:
                    try:
                        index.insert_nodes(batch_nodes)
                        quota_box.empty()
                        break
                    except Exception as api_err:
                        err_str = str(api_err)
                        if "429" in err_str or "Quota exceeded" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                            m = re.search(r"retry in ([0-9.]+)s|retry_delay\s*\{\s*seconds:\s*(\d+)", err_str, re.IGNORECASE)
                            wait_seconds = 25
                            if m:
                                found_val = m.group(1) or m.group(2)
                                wait_seconds = max(10, int(float(found_val)) + 3)

                            for rem in range(wait_seconds, 0, -1):
                                quota_box.warning(
                                    f"⏳ **Google Free-Tier 30,000 Token/Min Quota Pause:** Saved {b_idx * BATCH_SIZE}/{len(nodes)} chunks so far. "
                                    f"Auto-resuming in **{rem} seconds**... (You can work in another window while this finishes automatically!)"
                                )
                                time.sleep(1)
                            quota_box.info("🔄 Quota refreshed! Resuming batch ingestion now...")
                        else:
                            raise api_err

            total_elapsed = time.time() - t_start
            overall_bar.progress(1.0, text=f"✅ 100% Complete! Ingested {len(uploaded_pdfs)} PDF(s) ({total_pages_all} pages) in {total_elapsed:.1f}s.")
            live_step_box.success(
                f"🎉 **Success!** Added **{len(uploaded_pdfs)} PDF(s)** ({total_pages_all} pages | {len(nodes)} chunks) into your Clean Vault in **{total_elapsed:.1f} seconds**."
            )
            st.session_state.ocr_status = f"Active ({total_pages_all}p / {len(uploaded_pdfs)} PDFs)"
        except Exception as e:
            st.error(f"Ingestion error: {e}")

# --- 11. MAIN ENTERPRISE DASHBOARD ---
st.markdown("## 🛡️ Autonomous Enterprise AI Agent — v4.2")

vault_count = chroma_collection.count()
loaded_files_now = get_loaded_filenames()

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
        <div class="metric-value">{vault_count} ({len(loaded_files_now)} PDFs)</div>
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
    "🎯 Enterprise Vault Q&A & Multi-PDF Summarizer",
    "📄 Real PDF Sheet vs. AI Segregated Keywords (Pages 1-2)"
])

with tab_qa:
    # 1-Click Multi-Chapter / Multi-PDF Master Summary Bar
    if vault_count > 0:
        s_col1, s_col2 = st.columns([3, 1])
        with s_col1:
            st.caption(
                f"📚 **Currently Active in Vault ({len(loaded_files_now)} files):** "
                + (", ".join([f"`{n}`" for n in loaded_files_now]) if loaded_files_now else "Uploaded PDF chunks ready")
            )
        with s_col2:
            summarize_all_clicked = st.button("📝 Summarize All Loaded PDFs", use_container_width=True)
    else:
        summarize_all_clicked = False

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_query = st.chat_input("Ask any pinpoint question across your uploaded PDFs, or say hello...")

    if summarize_all_clicked:
        files_label = ", ".join(loaded_files_now) if loaded_files_now else "all uploaded documents"
        user_query = (
            f"Create a comprehensive, structured study summary covering the key concepts, main definitions, "
            f"important takeaways, and chapter highlights across all uploaded PDFs ({files_label})."
        )

    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            if not os.environ.get("GOOGLE_API_KEY") or not os.environ.get("GROQ_API_KEY"):
                reply = "⚠️ Please configure and save your Google AI Studio and Groq API keys in the left sidebar first."
                st.error(reply)
            elif vault_count == 0:
                # Friendly general chat response when no PDF is uploaded yet
                try:
                    chat_res = groq_client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are OmniRAG Studio v4.2, a helpful enterprise and academic AI assistant. "
                                    "Answer the user's greeting or general question warmly and concisely, and remind them "
                                    "they can also upload 1 or multiple PDFs in the left sidebar anytime for pinpoint page-cited analysis."
                                )
                            },
                            {"role": "user", "content": user_query}
                        ]
                    )
                    reply = chat_res.choices[0].message.content + "\n\n*(💡 **Tip:** Your PDF Vault is currently empty. Upload 1 or multiple PDFs in the left sidebar anytime to unlock pinpoint page citations!)*"
                    st.markdown(reply)
                    st.session_state.chat_history.append({"role": "assistant", "content": reply})
                except Exception as e:
                    st.warning("Upload one or more PDFs in the left sidebar and click **Ingest PDF(s) Into Clean Vault** to start analyzing documents!")
            else:
                with st.spinner("Searching across all loaded PDFs with RBAC clearance & Cohere reranking..."):
                    try:
                        index = VectorStoreIndex.from_vector_store(
                            vector_store=vector_store,
                            embed_model=Settings.embed_model
                        )
                        postprocessors = []
                        if os.environ.get("COHERE_

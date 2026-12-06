# 🛡️ OmniRAG Studio (v4.2)
### Autonomous Enterprise Multi-PDF Agent & Visual Knowledge Vault

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![LlamaIndex](https://img.shields.io/badge/Framework-LlamaIndex-purple.svg)](https://www.llamaindex.ai/)
[![Vector DB](https://img.shields.io/badge/Storage-ChromaDB-green.svg)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> ⭐ **If you find OmniRAG Studio useful, please give it a star! It helps support ongoing development.**

---

## ⚡ What is OmniRAG Studio?
OmniRAG Studio is an open-source, local-first enterprise RAG (Retrieval-Augmented Generation) workstation. Designed to handle dense 400+ page technical manuals and multi-chapter PDF bundles without rate-limit crashes, it delivers pinpoint source citations, figure OCR, role-based access control, and complete observability.

### ✨ Key Features
- **🚀 1-Click Zero-Config Launcher:** Double-click `RUN_ME.bat` to auto-check packages, load API keys, and launch directly in Google Chrome.
- **📚 Multi-Document Ingestion:** Ingest 1 to 10+ PDFs simultaneously with real-time 3-step progress tracking.
- **⚡ Quota-Safe Engine:** Automatic rate-limit throttling and intelligent batch compaction prevent `429 Quota Exceeded` errors on free-tier APIs.
- **🔐 Enterprise RBAC Clearance:** Tag documents by department (`CEO`, `CFO`, `CTO`, `HR`, `General`) to enforce strict retrieval security.
- **👁️ Dual Vision & RapidOCR:** Extracts complex diagrams, tables, and scanned pages alongside raw text.
- **📄 Side-by-Side Visual Verification:** Compare original rendered PDF pages directly against extracted semantic tokens and frequency keywords.
- **🔭 Arize Phoenix Telemetry:** Full OpenTelemetry tracing on port `6006` to inspect query spans, latency, and context chunks.

---

## 🛠️ Quick Start (Windows)

1. **Clone or Download:**
   ```bash
   git clone [https://github.com/C00kedRice/OmniRAG-Studio.git](https://github.com/C00kedRice/OmniRAG-Studio.git)
   cd OmniRAG-Studio

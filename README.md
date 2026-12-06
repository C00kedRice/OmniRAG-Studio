# 🛡️ OmniRAG Studio

Production-grade multimodal RAG agent built with LlamaIndex, Groq, and ChromaDB. Uses vision OCR to extract data from embedded PDF diagrams and scanned memos, hybrid retrieval with Cohere reranking, and RBAC security.

## 🚀 Quick Start (1-Click Setup for Users)

Follow these simple steps to run OmniRAG Studio on your local machine:

### 1. Clone or Download the Repository
- Click the green **Code** button at the top right of this page and select **Download ZIP**.
- Extract the ZIP folder on your computer.

### 2. Set Up Your API Keys (Crucial)
1. In the extracted folder, find the file named `.env.example`.
2. Make a copy of it and rename the copy to exactly **`.env`**.
3. Open `.env` in Notepad or any text editor and paste your personal API keys:

```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
COHERE_API_KEY=your_cohere_api_key_here
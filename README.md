
# 🚀 OpenAI Multimodal RAG System

Enterprise-ready Retrieval Augmented Generation (RAG) platform supporting:

- 📄 PDFs (text + scanned)
- 📝 Word (DOCX)
- 📊 Excel (XLSX / XLSM)
- 📑 PowerPoint (PPTX)
- 📋 CSV
- 🖼 Images (JPG / PNG via OCR)
- 📦 ZIP archives
- 📁 Multiple file uploads
- 🧠 Session-based conversational memory
- 🔎 Source-grounded responses

---

# 🧠 What This System Does

This solution allows users to:

1. Upload multiple documents (or ZIP folder)
2. Automatically extract text (including OCR for images & scanned PDFs)
3. Convert documents into OpenAI embeddings
4. Perform semantic search across all uploaded content
5. Generate grounded responses using GPT
6. View exact source documents used
7. Ask follow-up questions with session memory

---

# 🏗 System Architecture

## High-Level Flow

User → FastAPI Backend → Multimodal Loader → OCR (if needed) → Chunking → OpenAI Embeddings → Local Vector Store  
User Query → Query Embedding → Vector Search → Context Build → OpenAI GPT → Response + Sources

---

# 📦 Repository Structure

app/
 ├── serve.py              # FastAPI server + UI  
 ├── ingest_service.py     # Ingestion pipeline  
 ├── rag.py                # Retrieval + Generation logic  
 ├── indexer.py            # Embedding index builder/loader  
 ├── loaders.py            # Multimodal document loading + OCR  
 ├── embeddings.py         # OpenAI embedding calls  
 ├── openai_client.py      # API client initialization  
 ├── session_memory.py     # Conversation memory manager  
 └── config.py             # System configuration  

artifacts/
 ├── embeddings.npy  
 ├── chunks.jsonl  

---

# 🛠 Installation

## 1️⃣ Create virtual environment

python3 -m venv .venv  
source .venv/bin/activate  

## 2️⃣ Install dependencies

pip install -U pip  
pip install -r requirements.txt  

If using OCR:

brew install tesseract  
brew install poppler  
pip install pillow pytesseract pdf2image  

## 3️⃣ Set OpenAI API key

Create a .env file:

OPENAI_API_KEY=your_api_key_here  

Or export manually:

export OPENAI_API_KEY="your_api_key_here"

---

# 🚀 How to Run

python -m uvicorn app.serve:app --reload --port 8000  

Open browser:

http://127.0.0.1:8000

---

# 📥 Ingestion Options

Option 1 — Upload multiple files via UI  
Option 2 — Upload ZIP archive  
Option 3 — CLI ingestion  

python ingest.py --input data --clean  

---

# 🔎 Query Flow

1. User submits question  
2. Query embedded via OpenAI  
3. Cosine similarity retrieval  
4. Top-K chunks selected  
5. GPT generates grounded response  
6. Sources displayed  

---

# 🧠 Session Memory

- Each browser session has unique session_id  
- Stores previous user & assistant messages  
- Enables follow-up questions  
- Memory resets if server restarts  

---

# 🖼 Multimodal Support

Image → OCR → Text → Chunk → Embed  
Scanned PDF → Render pages → OCR → Text → Embed  

---

# 🔐 Security

- API key loaded from environment  
- Documents processed locally  
- Embeddings stored locally  
- No external document storage  

---

# 📈 Extensibility

- Replace local vector store with Pinecone / Qdrant  
- Add persistent session memory (Redis)  
- Add authentication & RBAC  
- Add logging & monitoring  

---

# 🎯 Summary

A lightweight, modular, OpenAI-powered multimodal RAG system designed for enterprise-ready deployment with:

✔ Multiple document ingestion  
✔ Multimodal support  
✔ Grounded GPT responses  
✔ Source transparency  
✔ Session memory  


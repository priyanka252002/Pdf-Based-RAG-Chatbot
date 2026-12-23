# PDF-Based RAG Chatbot

## Project Overview
A PDF-based Question Answering Chatbot built using Retrieval-Augmented Generation (RAG). It allows users to ask questions about a PDF document and receive relevant, context-based answers using Google Gemini.

## Objectives
- Extract meaningful text from PDF documents.
- Split documents into smaller chunks for efficient retrieval.
- Generate vector embeddings using Hugging Face.
- Store and retrieve document embeddings using FAISS.
- Generate answers using Google Gemini based on retrieved document context.

## Technologies Used
- **Programming Language:** Python
- **Web Framework:** Flask
- **LLM:** Google Gemini API
- **Framework:** LangChain
- **PDF Processing:** PyPDFLoader
- **Text Splitting:** RecursiveCharacterTextSplitter
- **Embeddings:** Hugging Face (`all-mpnet-base-v2`)
- **Vector Database:** FAISS
- **Frontend:** HTML

## Project Workflow
1. Load the PDF document.
2. Extract text using PyPDFLoader.
3. Split extracted text into chunks.
4. Generate embeddings for each chunk.
5. Store embeddings in the FAISS vector database.
6. Accept a user's question through the Flask application.
7. Retrieve the top 3 relevant document chunks.
8. Send the retrieved context and question to Gemini.
9. Display the generated answer to the user.

## Project Structure

```text
Pdf-Based-RAG-Chatbot/
│
├── app.py
├── batchjob.py
├── templates/
│   └── display.html
├── document/
│   └── tcs.pdf
├── faiss_index/
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository
```bash
git clone https://github.com/priyanka252002/Pdf-Based-RAG-Chatbot.git
cd Pdf-Based-RAG-Chatbot
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv
```

Windows PowerShell:
```powershell
venv\Scripts\Activate.ps1
```

### 3. Install dependencies
Install the required packages used by the project:
```bash
pip install flask python-dotenv google-genai langchain langchain-community langchain-huggingface pypdf faiss-cpu sentence-transformers
```

### 4. Configure the API key
Create a `.env` file using `.env.example` as a template.

Add your own Gemini API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Never upload your actual API key to GitHub.

### 5. Add the PDF document
Place your PDF file inside the `document/` folder using the filename expected by `batchjob.py`.

### 6. Generate the FAISS index
```bash
python batchjob.py
```

### 7. Run the Flask application
```bash
python app.py
```

Open the application in your browser at:
`http://127.0.0.1:5000`

## Key Features
- PDF-based question answering.
- Semantic search using Hugging Face embeddings.
- Context retrieval using FAISS.
- AI-generated answers using Google Gemini.
- Flask-based web interface.

## Conclusion
This project demonstrates how Retrieval-Augmented Generation can combine document retrieval with Large Language Models to build a context-aware question-answering application. It helped me gain practical experience with LangChain, vector databases, embeddings, Flask, and Generative AI.
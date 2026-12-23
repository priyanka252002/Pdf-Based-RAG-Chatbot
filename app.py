
import os
from pathlib import Path

from flask import Flask, render_template, request, jsonify
from google import genai
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# Load environment variables
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


app = Flask(__name__)

# Project paths
FAISS_PATH = BASE_DIR / "faiss_index"

# Get Gemini API key from .env
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing. Please configure your .env file."
    )

# Initialize Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)


# Load embedding model once
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)


# Load existing FAISS vector database
if not FAISS_PATH.exists():
    raise FileNotFoundError(
        "FAISS index not found. Please run batchjob.py first."
    )

vector_store = FAISS.load_local(
    str(FAISS_PATH),
    embeddings,
    allow_dangerous_deserialization=True
)


def get_answer(question):

    # Search for the 3 most relevant PDF chunks
    docs = vector_store.similarity_search(question, k=3)

    if not docs:
        return "Answer not available in the document."

    # Combine retrieved chunks into context
    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    # Prepare prompt
    prompt = f"""
You are a question-answering assistant.

Answer the question using only the provided context.
Do not use outside knowledge or invent information.

If the answer is not present in the context, respond:
"Answer not available in the document."

Context:
{context}

Question:
{question}

Answer:
"""

    # Generate answer using Gemini
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text or "Answer not available in the document."


# Home page: display.html
@app.route("/", methods=["GET", "POST"])
def home():

    question = ""
    answer = ""
    error = ""

    if request.method == "POST":

        question = request.form.get("question", "").strip()

        if not question:
            error = "Please enter a question."

        else:
            try:
                answer = get_answer(question)

            except Exception:
                app.logger.exception(
                    "Error while generating answer"
                )

                error = (
                    "Unable to generate an answer. "
                    "Please check the terminal."
                )

    return render_template(
        "display.html",
        question=question,
        answer=answer,
        error=error
    )


# API endpoint: accepts JSON requests
@app.route("/ask", methods=["POST"])
def ask():

    data = request.get_json(silent=True) or {}
    question = data.get("question", "")

    if not isinstance(question, str) or not question.strip():

        return jsonify({
            "error": "Please provide a valid question."
        }), 400

    question = question.strip()

    try:
        answer = get_answer(question)

        return jsonify({
            "question": question,
            "answer": answer
        })

    except Exception:

        app.logger.exception(
            "Error in /ask endpoint"
        )

        return jsonify({
            "error": "Unable to generate an answer."
        }), 500


if __name__ == "__main__":
    app.run(debug=True)

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os

from app import (
    load_nab_json_files,
    split_documents,
    load_or_build_vectorstore,
    answer_question,
    build_llm,
    OLLAMA_MODEL,
    SPECIALIST_KEYWORDS,
    HANDOFF_PHRASES,
    connect_to_specialist,
    save_to_history,
)
from dotenv import load_dotenv

# Load .env
load_dotenv()

# Initialise Flask
server = Flask(__name__)
CORS(server)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("Initialising chatbot backend...")

# Load documents
data_folder = os.path.join(BASE_DIR, "data")

print("Loading NAB documents...")
documents = load_nab_json_files(data_folder)
print(f"Loaded {len(documents)} document(s).")

if not documents:
    raise ValueError("No valid documents found in the data folder.")

# Split documents
print("Splitting documents...")
chunks = split_documents(documents)
print(f"Created {len(chunks)} chunk(s).")

# Build/load vectorstore
print("Initialising vector database...")
vectorstore = load_or_build_vectorstore(chunks)

# Load Gemma via Ollama — no API key needed
print(f"Loading Gemma model via Ollama ({OLLAMA_MODEL})...")
llm = build_llm()

print("Chatbot backend ready!")


# ---------------- FRONTEND ---------------- #

@server.route("/")
def serve_home():
    return send_from_directory(BASE_DIR, "index.html")


@server.route("/style.css")
def serve_css():
    return send_from_directory(BASE_DIR, "style.css")


@server.route("/script.js")
def serve_js():
    return send_from_directory(BASE_DIR, "script.js")


# ---------------- CHAT API ---------------- #

@server.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json()
        user_message = data.get("message", "").strip()

        if not user_message:
            return jsonify({"answer": "Please enter a question."})

        # Check if user is asking for a human specialist
        if any(keyword in user_message.lower() for keyword in SPECIALIST_KEYWORDS):
            return jsonify({"answer": connect_to_specialist()})

        answer = answer_question(user_message, vectorstore, llm)

        save_to_history(user_message, answer)

        # Flag handoff in response if triggered
        handoff = any(phrase in answer.lower() for phrase in HANDOFF_PHRASES)

        return jsonify({"answer": answer, "handoff": handoff})

    except Exception as e:
        return jsonify({"answer": f"Error: {str(e)}"})


# ---------------- RUN ---------------- #

if __name__ == "__main__":
    server.run(debug=True)
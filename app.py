"""
NAB Banking Assistant Chatbot
------------------------------
This chatbot answers questions about NAB banking services using
a Retrieval-Augmented Generation (RAG) approach. It loads NAB
documents from a local folder, stores them in a FAISS vector
database, and uses Gemma via Ollama to generate answers based only
on the retrieved content.
"""

import os
import json
import glob
from typing import List

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

# Load environment variables
load_dotenv(dotenv_path="C:/Users/NIKHILA/OneDrive/Desktop/nab-chatbot/.env")

# Saved FAISS index path
FAISS_INDEX_PATH = "faiss_index"

# Local embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Gemma model via Ollama — free, local, no API key needed
OLLAMA_MODEL = "gemma4:e4b"

# ── Chat History Store ─────────────────────────────────────────────────────────
MAX_HISTORY_TURNS = 5

chat_history: List[dict] = []


def format_chat_history(history: List[dict]) -> str:
    """Format chat history into a readable string for the prompt."""
    if not history:
        return "No previous conversation."
    lines = []
    for msg in history:
        role = "Customer" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def save_to_history(user_message: str, bot_reply: str):
    """Save a turn to chat history, trimming if it exceeds MAX_HISTORY_TURNS."""
    chat_history.append({"role": "user", "content": user_message})
    chat_history.append({"role": "assistant", "content": bot_reply})

    max_messages = MAX_HISTORY_TURNS * 2
    if len(chat_history) > max_messages:
        del chat_history[: len(chat_history) - max_messages]


# ── Specialist Handoff ─────────────────────────────────────────────────────────
SPECIALIST_KEYWORDS = [
    "speak to someone", "talk to a person", "human", "specialist",
    "agent", "real person", "call me", "not helpful", "escalate",
    "connect me", "transfer me",
]

HANDOFF_PHRASES = [
    "for security reasons, i'm unable to share",
    "i'll connect you with one of our nab specialists",
    "this is something our specialist team handles directly",
]


def connect_to_specialist() -> str:
    """Return a specialist handoff message."""
    return (
        "I'll connect you with one of our NAB specialists who can assist you further.\n\n"
        "  Phone:    13 22 65\n"
        "  Hours:    Mon-Fri 8am-8pm | Sat 9am-6pm AEST\n"
        "  Online:   nab.com.au/contact-us\n"
        "  Branch:   Visit your nearest NAB branch\n\n"
        "Our specialists are ready to help you personally.\n"
        "Thank you for chatting with us. Have a great day!"
    )


# ── Text Cleaning ──────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """Remove common website navigation noise from scraped content."""
    unwanted_phrases = [
        "Skip to login",
        "Skip to main content",
        "Skip to chat",
        "Please enable JavaScript and come back so you can see the complete page.",
        "Apologies but the Important Information section you are trying to view is not displaying properly at the moment.",
        "Update your browser.",
    ]
    for phrase in unwanted_phrases:
        text = text.replace(phrase, " ")
    text = " ".join(text.split())
    return text.strip()


# ── Document Loading ───────────────────────────────────────────────────────────
def load_nab_json_files(folder_path: str) -> List[Document]:
    """Load all JSON files recursively from the data folder."""
    documents = []
    json_files = glob.glob(os.path.join(folder_path, "**", "*.json"), recursive=True)

    for file_path in json_files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            content = data.get("content", "")
            title = data.get("title") or data.get("ogtitle") or os.path.basename(file_path)
            source = data.get("documentreference", file_path)

            if not content or len(content.strip()) < 30:
                continue

            cleaned_content = clean_text(content)

            if len(cleaned_content) < 30:
                continue

            documents.append(
                Document(
                    page_content=cleaned_content,
                    metadata={
                        "title": title,
                        "source": source,
                        "file_name": os.path.basename(file_path),
                        "folder": os.path.basename(os.path.dirname(file_path)),
                    },
                )
            )

        except Exception as e:
            print(f"Skipping {file_path} due to error: {e}")

    return documents


# ── Chunking ───────────────────────────────────────────────────────────────────
def split_documents(documents: List[Document]) -> List[Document]:
    """Split documents into smaller chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(documents)
    chunks = [c for c in chunks if len(c.page_content.strip()) >= 30]
    return chunks


# ── Embeddings ─────────────────────────────────────────────────────────────────
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load local HuggingFace embeddings."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ── Vector Store ───────────────────────────────────────────────────────────────
def load_or_build_vectorstore(chunks: List[Document]) -> FAISS:
    """Load saved FAISS index or build it if not available."""
    print("Loading embedding model...")
    embeddings = get_embeddings()

    if os.path.exists(FAISS_INDEX_PATH):
        print("Loading existing vector index from disk...")
        vectorstore = FAISS.load_local(
            FAISS_INDEX_PATH,
            embeddings,
            allow_dangerous_deserialization=True,
        )
    else:
        print("Building new vector index (this may take a moment)...")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(FAISS_INDEX_PATH)
        print(f"Index saved to '{FAISS_INDEX_PATH}/' — future runs will load instantly.")

    return vectorstore


# ── Token Estimator ────────────────────────────────────────────────────────────
def estimate_token_count(text: str) -> int:
    """Rough token estimate: ~4 characters per token."""
    return len(text) // 4


# ── LLM Builder ───────────────────────────────────────────────────────────────
def build_llm() -> Ollama:
    """Build and return the Ollama Gemma LLM."""
    return Ollama(model=OLLAMA_MODEL)


# ── Answer Function ────────────────────────────────────────────────────────────
answer_cache = {}
def normalise_question(question: str) -> str:
    """Normalise question so repeated questions match better."""
    return " ".join(question.lower().strip().split())

def answer_question(query: str, vectorstore: FAISS, llm) -> str:
    cache_key = normalise_question(query)

    if cache_key in answer_cache:
        print("[Cache hit] Returning saved answer.")
        return answer_cache[cache_key]

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 8,
            "fetch_k": 30,
            "lambda_mult": 0.7,
        },
    )

    retrieved_docs = retriever.invoke(query)

    retrieved_docs = [
        doc for doc in retrieved_docs
        if any(
            word in doc.page_content.lower()
            for word in ["step", "log in", "click", "select", "enter", "reset", "password"]
        )
    ] or retrieved_docs

    context = "\n\n".join(
        f"Source: {doc.metadata.get('title', 'Unknown')}\n{doc.page_content}"
        for doc in retrieved_docs
    )

    history_text = format_chat_history(chat_history)

    
    prompt = f"""You are a friendly and professional NAB (National Australia Bank) customer support assistant.

PERSONALITY:
- Be warm, clear, and conversational.
- If the user greets (hi, hello, hey), respond with a simple greeting only.
- If the user says thanks or bye, respond naturally and end politely.
- Use chat history ONLY if the question is a direct follow-up (e.g. "tell me more", "what about fees?")
- If the question is new or unrelated, ignore previous conversation and answer fresh.
- Never say "as I mentioned earlier" unless it is clearly a follow-up.

FORMATTING:
- Steps → use:
  Step 1: ...
  Step 2: ...
- Rates or tiers → show each on a new line with a clear header and divider (──────)
- Interest + comparison rates → show on separate lines
- Never write rates in paragraphs
- No markdown symbols like **, *, #

TONE RULES:
- Speak naturally like a real banking assistant.
- Do NOT say:
  "based on the available information"
  "according to the context"
  "from the provided documents"
  "refer to source materials"
- Do NOT mention context, documents, or where the answer came from.
- Do NOT sound like a report or summary.
- End answers cleanly without generic closing lines.

SENSITIVE DATA:
If the user asks to REVEAL or GENERATE actual:
- account numbers
- passwords or PINs
- API keys or tokens
- credit card details
- personal identification details

Respond with:
"For security reasons, I'm unable to share that. Please contact NAB on 13 22 65 (Mon-Fri 8am-8pm, Sat 9am-6pm AEST) or visit nab.com.au/contact-us"

GENERAL RULES:
- Answer how-to and process questions clearly with step-by-step instructions.
- Always extract and present steps if available.
- Do NOT summarise guides or say "refer to video/guide".
- Each question must be answered independently.
- Do NOT reuse previous answers for different questions.
- Do NOT guess rates, fees, or product details.

FALLBACK:
- If exact details are missing, give the closest helpful answer using general banking knowledge.
- Definitions (e.g. LVR, interest rate, PayID) should ALWAYS be answered.
- Only mention contacting NAB if the user explicitly asks for help or the situation requires escalation.



Chat History:
{history_text}

Context:
{context}

Question:
{query}

Answer:"""

    print(f"[Token estimate] ~{estimate_token_count(prompt)} tokens for this request.")

    response = llm.invoke(prompt)

    if isinstance(response, str):
        answer = response
    elif hasattr(response, "content"):
        answer = response.content
    else:
        answer = str(response)

    answer_cache[cache_key] = answer
    save_to_history(query, answer)

    return answer

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    data_folder = "data"

    if os.path.exists(FAISS_INDEX_PATH):
        chunks = []
    else:
        print("Loading NAB JSON files...")
        docs = load_nab_json_files(data_folder)
        print(f"Loaded {len(docs)} documents.")

        if not docs:
            raise ValueError("No valid JSON documents found. Check your data folder path.")

        print("Splitting documents into chunks...")
        chunks = split_documents(docs)
        print(f"Created {len(chunks)} chunks.")

    print("Initialising vector database...")
    vectorstore = load_or_build_vectorstore(chunks)

    print(f"Loading Gemma model via Ollama ({OLLAMA_MODEL})...")
    llm = build_llm()

    print("\nNAB Assistant is ready. Type 'exit' to quit.\n")

    while True:
        query = input("You: ").strip()

        if not query:
            continue

        if query.lower() in {"exit", "quit"}:
            print("Assistant: Goodbye! Have a great day.")
            break

        if any(keyword in query.lower() for keyword in SPECIALIST_KEYWORDS):
            print(f"\nAssistant: {connect_to_specialist()}\n")
            break

        try:
            answer = answer_question(query, vectorstore, llm)
            print(f"\nAssistant: {answer}\n")

            save_to_history(query, answer)

            if any(phrase in answer.lower() for phrase in HANDOFF_PHRASES):
                print("[ Session ended — user directed to specialist ]\n")
                break

        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
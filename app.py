from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import json
import os
import math
import logging
from groq import Groq
from sentence_transformers import SentenceTransformer  # pip install sentence-transformers==3.0.0

# ============================================================
# SETUP
# ============================================================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=BASE_DIR)
CORS(app)

# ✅ REPLACE THIS WITH YOUR GROQ API KEY
# Get your FREE key at: https://console.groq.com → API Keys
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
groq_client = Groq(api_key=GROQ_API_KEY)

# ✅ FREE local embedding model (no API key needed!)
# Downloads automatically on first run (~90MB, one time only)
logger.info("📦 Loading embedding model (first run may take a minute)...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
logger.info("✅ Embedding model ready!")

# In-memory storage
vector_store = []    # stores {title, content, embedding}
chat_sessions = {}   # stores conversation history per session

# ============================================================
# STEP 1: LOAD AND CHUNK DOCUMENTS
# ============================================================
def chunk_text(text, chunk_size=400):
    """Split text into chunks of roughly chunk_size characters"""
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0

    for word in words:
        current_chunk.append(word)
        current_length += len(word) + 1
        if current_length >= chunk_size:
            chunks.append(' '.join(current_chunk))
            current_chunk = []
            current_length = 0

    if current_chunk:
        chunks.append(' '.join(current_chunk))

    return chunks

# ============================================================
# STEP 2: GENERATE EMBEDDINGS (FREE — runs locally!)
# ============================================================
def get_embedding(text):
    """Convert text into a vector using local sentence-transformers model"""
    embedding = embedding_model.encode(text).tolist()
    return embedding

# ============================================================
# STEP 3: SIMILARITY SEARCH (Cosine Similarity)
# ============================================================
def cosine_similarity(vec1, vec2):
    """
    Measures how similar two vectors are.
    Returns a score between -1 and 1 (1 = identical, 0 = unrelated)
    """
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    magnitude1 = math.sqrt(sum(a ** 2 for a in vec1))
    magnitude2 = math.sqrt(sum(b ** 2 for b in vec2))

    if magnitude1 == 0 or magnitude2 == 0:
        return 0

    return dot_product / (magnitude1 * magnitude2)

def search_similar_chunks(query_embedding, top_k=3, threshold=0.3):
    """Find the top_k most relevant document chunks for the user's query"""
    scores = []

    for item in vector_store:
        score = cosine_similarity(query_embedding, item['embedding'])
        scores.append((score, item))

    # Sort by score (highest first)
    scores.sort(key=lambda x: x[0], reverse=True)

    # Only return results above the similarity threshold
    top_results = [(score, item) for score, item in scores[:top_k] if score >= threshold]

    logger.info(f"Top similarity scores: {[round(s, 3) for s, _ in scores[:5]]}")
    return top_results

# ============================================================
# STEP 4: BUILD PROMPT WITH CONTEXT
# ============================================================
def build_prompt(retrieved_chunks, conversation_history, user_question):
    """Construct the full prompt to send to Groq LLM"""

    context_text = ""
    for i, (score, chunk) in enumerate(retrieved_chunks):
        context_text += f"\n[Document {i+1}: {chunk['title']} (relevance: {round(score*100)}%)]\n"
        context_text += chunk['content'] + "\n"

    history_text = ""
    recent_history = conversation_history[-6:]
    for msg in recent_history:
        role = "User" if msg['role'] == 'user' else "Assistant"
        history_text += f"{role}: {msg['content']}\n"

    prompt = f"""You are a helpful customer support assistant. Answer the user's question based ONLY on the provided documents below.
If the answer is not in the documents, say "I don't have information about that in my knowledge base."
Be concise, friendly, and accurate.

=== RELEVANT DOCUMENTS ===
{context_text}

=== CONVERSATION HISTORY ===
{history_text}

=== CURRENT QUESTION ===
{user_question}

=== YOUR ANSWER ==="""

    return prompt

# ============================================================
# INITIALIZE: Load documents and generate embeddings on startup
# ============================================================
def initialize_knowledge_base():
    """Load docs.json, chunk documents, and generate embeddings"""
    logger.info("🚀 Initializing knowledge base...")

    with open(os.path.join(BASE_DIR, 'docs.json'), 'r') as f:
        documents = json.load(f)

    for doc in documents:
        chunks = chunk_text(doc['content'])
        for chunk in chunks:
            try:
                embedding = get_embedding(chunk)
                vector_store.append({
                    'title': doc['title'],
                    'content': chunk,
                    'embedding': embedding
                })
                logger.info(f"✅ Embedded chunk from: {doc['title']}")
            except Exception as e:
                logger.error(f"❌ Error embedding chunk: {e}")
                raise e

    logger.info(f"✅ Knowledge base ready: {len(vector_store)} chunks loaded!")

# ============================================================
# API ENDPOINT: POST /api/chat
# ============================================================
@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()

        if not data or 'message' not in data or 'sessionId' not in data:
            return jsonify({"error": "Missing 'message' or 'sessionId'"}), 400

        session_id = data['sessionId']
        user_message = data['message'].strip()

        if not user_message:
            return jsonify({"error": "Message cannot be empty"}), 400

        if session_id not in chat_sessions:
            chat_sessions[session_id] = []

        conversation_history = chat_sessions[session_id]

        # STEP 1: Embed the user's query (locally, FREE!)
        query_embedding = get_embedding(user_message)

        # STEP 2: Retrieve similar chunks
        retrieved_chunks = search_similar_chunks(query_embedding, top_k=3, threshold=0.3)

        # STEP 3: Check if we found relevant content
        if not retrieved_chunks:
            reply = "I'm sorry, I don't have specific information about that in my knowledge base. Please contact our support team at support@example.com for further assistance."
            tokens_used = 0
        else:
            # STEP 4: Build prompt and call Groq LLM
            prompt = build_prompt(retrieved_chunks, conversation_history, user_message)

            response = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",   # Fast & free Groq model!
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=500
            )

            reply = response.choices[0].message.content.strip()
            tokens_used = response.usage.total_tokens

        # STEP 5: Update conversation history
        conversation_history.append({"role": "user", "content": user_message})
        conversation_history.append({"role": "assistant", "content": reply})

        if len(conversation_history) > 10:
            chat_sessions[session_id] = conversation_history[-10:]

        return jsonify({
            "reply": reply,
            "tokensUsed": tokens_used,
            "retrievedChunks": len(retrieved_chunks),
            "sources": [chunk['title'] for _, chunk in retrieved_chunks]
        })

    except Exception as e:
        logger.error(f"Error in /api/chat: {str(e)}")
        return jsonify({"error": f"Server error: {str(e)}"}), 500

# ============================================================
# Serve the frontend
# ============================================================
@app.route('/')
def index():
    return send_from_directory(BASE_DIR, 'index.html')

# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    initialize_knowledge_base()
    logger.info("🌐 Server running at http://localhost:5000")
    app.run(debug=True, port=5000)
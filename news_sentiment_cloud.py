import requests
from transformers import pipeline
import os
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from groq import Groq
import streamlit as sl

sl.set_page_config(page_title="Stock News Analyzer using FAISS", layout="wide")
sl.title("📈 Stock News Analyzer")
sl.markdown("Analyze financial news sentiment and get AI-powered insights using RAG (Retrieval-Augmented Generation).")

# --- Secrets Management (Cloud-compatible) ---
# For local development: use .env file
# For Streamlit Cloud: use st.secrets (set in Cloud UI)
def get_api_keys():
    """Get API keys from st.secrets (Cloud) or .env (local)."""
    try:
        # Try Streamlit Cloud secrets first
        api = sl.secrets.get("MARKETAUX_API", "")
        groq_api = sl.secrets.get("GROQ_API", "")
        if api and groq_api:
            return api, groq_api
    except Exception:
        pass
    
    # Fallback to .env for local development
    from dotenv import load_dotenv
    load_dotenv()
    api = os.getenv('API', '')
    groq_api = os.getenv('AI_API', '')
    return api, groq_api

api, groq_api = get_api_keys()

if not api or not groq_api:
    sl.error("⚠️ API keys not configured. Please set MARKETAUX_API and GROQ_API in Streamlit Cloud secrets or .env file.")
    sl.stop()

# --- Model Loading ---
@sl.cache_resource
def load_model():
    """Load ML models (cached for performance)."""
    return {
        "sentiment": pipeline("text-classification", model="ProsusAI/finbert"),
        "embedder": SentenceTransformer('all-MiniLM-L6-v2'),
        "client": Groq(api_key=groq_api)
    }

models = load_model()
dimension = 384

# --- Session State for In-Memory Storage ---
# Cloud apps can't persist files, so we use session_state
if 'index' not in sl.session_state:
    sl.session_state.index = faiss.IndexFlatL2(dimension)
    sl.session_state.stored_metadata = []

# --- Functions ---
def fetch(stock):
    """Fetch and analyze news articles for a stock."""
    url = "https://api.marketaux.com/v1/news/all"
    params = {
        'symbols': stock,
        'filter_entities': 'true',
        'language': 'en',
        'api_token': api,
        'limit': 10
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        return f"❌ Connection Error: {e}"
    
    articles = data.get('data', [])
    if not articles:
        return "📭 No articles found for this stock."
    
    counter = 0
    for article in articles:
        headline = article.get('title', '')
        desc = article.get('description', '')
        full_text = f"{headline}. {desc}"
        
        # Sentiment analysis
        sent_res = models['sentiment'](full_text[:512])[0]
        
        # Vector embedding
        vector = models['embedder'].encode([full_text])
        faiss.normalize_L2(vector)
        sl.session_state.index.add(vector)
        
        # Store metadata
        metadata = {
            "stock": stock,
            "text": full_text,
            "sentiment": sent_res['label'],
            "score": sent_res['score'],
            "url": article.get('url', '')
        }
        sl.session_state.stored_metadata.append(metadata)
        counter += 1
    
    if counter > 0:
        return f"✅ Added {counter} articles for **{stock}**"
    return "📭 No new articles saved."


def retrieve(query, k=8):
    """Retrieve relevant articles using vector similarity search."""
    if sl.session_state.index.ntotal == 0:
        return []
    if not sl.session_state.stored_metadata:
        return []
    
    query_vector = models['embedder'].encode([query])
    faiss.normalize_L2(query_vector)
    distances, indices = sl.session_state.index.search(query_vector, k=k)
    
    results = []
    for idx in indices[0]:
        if idx != -1 and idx < len(sl.session_state.stored_metadata):
            item = sl.session_state.stored_metadata[idx]
            sentiment_emoji = "🟢" if item['sentiment'] == 'positive' else "🔴" if item['sentiment'] == 'negative' else "🟡"
            text = f"{sentiment_emoji} [{item['stock']}] {item['text']}"
            results.append(text)
    
    return results


def generate_response(user_query):
    """Generate AI response using RAG pipeline."""
    context = retrieve(user_query)
    if not context:
        return "🔍 No relevant articles found. Try fetching news for a stock first."
    
    context_block = "\n\n".join(context)
    system_prompt = """You are a Wall Street Financial Analyst AI.
You have access to real-time financial news snippets provided in the context.
You must follow 4 rules:
1. Answer the user's questions using ONLY the provided news snippets, and nothing outside of that.
2. Quote specific headlines or stats from the text if possible.
3. If the answer is not in the text, say 'I don't have enough data on that.'
4. Keep the answer concise (at most 4 sentences)."""
    
    user_prompt = f"""
USER QUESTION: {user_query}
RELEVANT NEWS CONTEXT:
{context_block}
"""
    
    try:
        chat = models['client'].chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            model="llama-3.1-8b-instant",
            temperature=0.5
        )
        return chat.choices[0].message.content
    except Exception as e:
        return f"❌ Error generating response: {e}"


# --- UI Layout ---
with sl.sidebar:
    sl.header("📊 Database")
    sl.markdown(f"**Current articles:** {sl.session_state.index.ntotal}")
    
    stock_input = sl.text_input("Enter Stock Ticker (e.g. AAPL):", placeholder="AAPL").upper()
    
    if sl.button("📥 Get News", use_container_width=True):
        if not stock_input:
            sl.warning("Please enter a stock ticker.")
        else:
            with sl.spinner(f"Fetching news for {stock_input}..."):
                result = fetch(stock_input)
                if "Error" in result:
                    sl.error(result)
                else:
                    sl.success(result)
    
    if sl.button("🗑️ Clear Database", use_container_width=True):
        sl.session_state.index = faiss.IndexFlatL2(dimension)
        sl.session_state.stored_metadata = []
        sl.success("Database cleared!")
        sl.rerun()
    
    sl.divider()
    sl.markdown("""
    **How it works:**
    1. Enter a stock ticker
    2. Click "Get News" to fetch articles
    3. Ask questions about your stocks
    """)

# --- Chat Interface ---
if "messages" not in sl.session_state:
    sl.session_state.messages = []

# Display chat history
for message in sl.session_state.messages:
    with sl.chat_message(message["role"]):
        sl.markdown(message["content"])

# Chat input
if prompt := sl.chat_input("Ask about your stocks..."):
    # Display user message
    sl.chat_message("user").markdown(prompt)
    sl.session_state.messages.append({"role": "user", "content": prompt})
    
    # Generate and display assistant response
    with sl.chat_message("assistant"):
        with sl.spinner("Analyzing..."):
            response = generate_response(prompt)
        sl.markdown(response)
    sl.session_state.messages.append({"role": "assistant", "content": response})

import requests
from transformers import pipeline
import os
from dotenv import load_dotenv
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from groq import Groq
import streamlit as sl

sl.set_page_config(page_title="Stock News Analyzer using FAISS")
sl.title("Stock Analyzer")

load_dotenv()
api = os.getenv('API')
groq_api = os.getenv('AI_API')

DATA_DIR = "data"
index_file = os.path.join(DATA_DIR, "database.index")
metadata_file = os.path.join(DATA_DIR, "stock_data.pkl")
os.makedirs(DATA_DIR, exist_ok=True)

@sl.cache_resource
def load_model():
    return{
        "sentiment": pipeline("text-classification", model="ProsusAI/finbert"),
        "embedder": SentenceTransformer('all-MiniLM-L6-v2'),
        "client": Groq(api_key=groq_api)
    }

models = load_model()
dimension = 384

if os.path.exists(index_file) and os.path.exists(metadata_file):
    index = faiss.read_index(index_file)
    with open(metadata_file, "rb") as f:
        stored_metadata = pickle.load(f)
else:
    index = faiss.IndexFlatL2(dimension)
    stored_metadata = []

def fetch(stock):
    global index, stored_metadata

    url = "https://api.marketaux.com/v1/news/all"
    params = {
        'symbols': stock,
        'filter_entities': 'true',
        'language': 'en',
        'api_token': api,
        'limit': 10
    }

    try:
        response = requests.get(url, params=params)
        data = response.json()
    except Exception as e:
        return (f"Connection Error: {e}")
    
    articles = data.get('data', [])
    if not articles:
        return ("No articles found.")
    
    counter = 0
    for article in articles:
        headline = article['title']
        desc = article['description']
        full_text = f"{headline}. {desc}"
        
        sent_res = models['sentiment'](full_text[:512])[0]
        vector = models['embedder'].encode([full_text])
        faiss.normalize_L2(vector)
        index.add(vector)

        metadata = {
            "stock": stock,
            "text": full_text,
            "sentiment": sent_res['label'],
            "score": sent_res['score'],
            "url": article['url']
        }
        stored_metadata.append(metadata)
        counter += 1
    
    if(counter > 0):
        faiss.write_index(index, index_file)
        with open(metadata_file, "wb") as f:
            pickle.dump(stored_metadata, f)
        return f"Added {counter} articles for {stock}"
    return "No new articles saved."
    
def load():
    if not os.path.exists(index_file) or not os.path.exists(metadata_file):
        return None, None
    index = faiss.read_index(index_file)
    with open(metadata_file, "rb") as f:
        metadata = pickle.load(f)
    return index, metadata

def retrieve(query, k=8):

    global index, stored_metadata
    
    if 'index' not in globals() or index.ntotal == 0:
        return []
    if 'stored_metadata' not in globals() or not stored_metadata:
        return []
    
    query_vector = models['embedder'].encode([query])
    faiss.normalize_L2(query_vector)
    distances, indices = index.search(query_vector, k=k)
    results = []
    for idx in indices[0]:
        if idx != -1 and idx < len(stored_metadata):
            item = stored_metadata[idx]
            text = f"[{item['stock']}] {item['text']}"
            results.append(text)

    return results

def gen(user_query):
    context = retrieve(user_query)
    if not context:
        print("Nothing relevant was found in the database.")
        return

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

    chat = models['client'].chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        model="llama-3.1-8b-instant",
        temperature=0.5
    )

    return chat.choices[0].message.content


with sl.sidebar:
    sl.header("Database")
    stock_input = sl.text_input("Enter Stock Ticker (e.g. AAPL):").upper()
    if sl.button("Get News"):
        with sl.spinner("Getting News..."):
            result = fetch(stock_input)
            if "Error" in result:
                sl.error(result)
            else:
                sl.success(result)

if "messages" not in sl.session_state:
    sl.session_state.messages = []

for message in sl.session_state.messages:
    with sl.chat_message(message["role"]):
        sl.markdown(message["content"])

if prompt := sl.chat_input("Ask about your stocks."):
    sl.chat_message("user").markdown(prompt)
    sl.session_state.messages.append({"role": "user", "content": prompt})
    with sl.chat_message("assistant"):
        response = gen(prompt)
        sl.markdown(response)
    sl.session_state.messages.append({"role": "assistant", "content": response})
        
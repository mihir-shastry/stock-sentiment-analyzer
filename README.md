# 📈 Stock News Analyzer

A RAG (Retrieval-Augmented Generation) based Python application that analyzes financial news and provides AI-powered insights about stocks.

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red)
![License](https://img.shields.io/badge/License-MIT-green)

## 🌟 Live Demo

[![Streamlit App](https://img.shields.io/badge/Launch-App-blue)](https://share.streamlit.io/)

## ✨ Features

- **Real-time News Fetching**: Pulls latest financial news via Marketaux API
- **Sentiment Analysis**: Uses FinBERT (ProsusAI/finbert) for accurate financial sentiment detection
- **Vector Search**: FAISS-powered semantic search for relevant articles
- **RAG Pipeline**: Llama 3.1 generates answers based on retrieved news context
- **Interactive Chat**: Natural language queries about your stocks

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Streamlit UI                           │
├─────────────────────────────────────────────────────────────┤
│  News Fetcher  →  Sentiment Analysis  →  Vector Embedding  │
│       ↓                   ↓                    ↓            │
│  Marketaux API      FinBERT Model       SentenceTransformer │
│                                                 ↓            │
│                                        FAISS Vector DB      │
│                                                 ↓            │
│                                    RAG Query + Llama 3.1    │
└─────────────────────────────────────────────────────────────┘
```

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Frontend** | Streamlit | Interactive web UI |
| **Sentiment Analysis** | FinBERT (ProsusAI) | Financial text sentiment |
| **Embeddings** | Sentence Transformers | Vector representations |
| **Vector DB** | FAISS | Similarity search |
| **LLM** | Llama 3.1 (Groq) | Answer generation |
| **News API** | Marketaux | Financial news data |

## 📦 Installation

### Local Development

1. **Clone the repository**
   ```bash
   git clone https://github.com/mihir-shastry/stock-sentiment-analyzer.git
   cd stock-sentiment-analyzer
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up API keys**
   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   # Edit .streamlit/secrets.toml with your actual API keys
   ```
   
   Or create a `.env` file:
   ```
   API=your_marketaux_api_key
   AI_API=your_groq_api_key
   ```

5. **Run the app**
   ```bash
   streamlit run news_sentiment.py
   ```

### Streamlit Cloud Deployment

1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Sign in with GitHub
4. Click "Create app" → Select your repository
5. Set main file path: `news_sentiment_cloud.py`
6. In Advanced Settings, add your secrets:
   ```
   MARKETAUX_API = "your_key"
   GROQ_API = "your_key"
   ```
7. Click Deploy!

## 🔑 API Keys

You'll need API keys from:

1. **Marketaux API**: [marketaux.com](https://marketaux.com/) (Free tier available)
2. **Groq API**: [console.groq.com](https://console.groq.com/) (Free tier available)

## 📖 Usage

1. **Fetch News**: Enter a stock ticker (e.g., AAPL, TSLA, MSFT) and click "Get News"
2. **Ask Questions**: Use the chat interface to ask about your stocks
   - "What's the sentiment around Apple?"
   - "Compare Tesla and Rivian news"
   - "Any positive news about Microsoft?"

## 🧪 Example Queries

```
User: What's the market sentiment for NVIDIA?
Assistant: Based on recent news, NVIDIA shows predominantly positive sentiment. 
Key points include strong AI chip demand and data center revenue growth of 154% YoY...

User: Are there any concerns about Amazon?
Assistant: I don't have enough data on that. No recent articles mention specific concerns...
```

## 📁 Project Structure

```
stock-sentiment-analyzer/
├── news_sentiment.py          # Original app (local .env)
├── news_sentiment_cloud.py    # Cloud version (st.secrets)
├── requirements.txt           # Python dependencies
├── .streamlit/
│   └── secrets.toml           # Local secrets template
├── data/                      # Local storage (ephemeral on cloud)
│   ├── database.index
│   └── stock_data.pkl
├── test.py                    # API key debugging
├── database_tester.py         # Data inspection
├── .gitignore
└── README.md
```

## ⚠️ Cloud Limitations

- **In-Memory Storage**: Cloud deployments use session_state (data resets on restart)
- **Cold Starts**: First load may take 30-60 seconds while models load
- **Memory Limits**: Free tier has limited RAM; large vector databases may fail

## 🚀 Future Improvements

- [ ] Add persistent storage with PostgreSQL/Redis
- [ ] Implement user authentication
- [ ] Add portfolio tracking features
- [ ] Historical sentiment trends
- [ ] Email alerts for sentiment changes
- [ ] Mobile-responsive design

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Streamlit](https://streamlit.io/) for the amazing framework
- [ProsusAI](https://huggingface.co/ProsusAI/finbert) for the FinBERT model
- [Groq](https://groq.com/) for fast LLM inference
- [Marketaux](https://marketaux.com/) for the news API

---

Built with ❤️ by [Mihir Shastry](https://github.com/mihir-shastry)

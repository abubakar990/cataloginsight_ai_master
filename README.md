# 🛍️ CatalogInsightAI - Product Search Chatbot

An intelligent RAG-based product search chatbot that helps users find products from multiple sellers using natural language queries.

## Features

- 🗣️ **Natural Language Search** - Ask questions in plain English
- 💸 **Price Filtering** - Filter by price ranges, under/above specific amounts
- 🏷️ **Brand Comparison** - Search and compare products by brand
- 🤖 **Smart Recommendations** - AI-powered product suggestions
- 🔍 **Intelligent Query Understanding** - Understands complex queries with multiple filters

## Tech Stack

- **Python 3.14+**
- **Streamlit** - Web interface
- **LangChain** - LLM integration
- **ChromaDB** - Vector database for semantic search
- **Ollama** (optional) - Local LLM for responses
- **Sentence Transformers** - Embeddings

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd CatalogInsightAI-master
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Install and start Ollama for LLM responses:
```bash
# Download from https://ollama.ai
ollama serve
ollama pull llama3.2
```

## Usage

### Run Streamlit App

```bash
streamlit run streamlit_app.py
```

The app will be available at `http://localhost:8501`

### Run API Server

```bash
python api_server.py
```

API will be available at `http://localhost:8000`

## Example Queries

- "Find mobile phones under 50000"
- "Show me air conditioners between 100000 to 150000"
- "Best Samsung phone with 128GB storage"
- "Cheapest 1.5 ton AC"
- "Compare Gree and Dawlance ACs"

## Project Structure

```
CatalogInsightAI-master/
├── streamlit_app.py          # Streamlit web interface
├── rag_chatbot.py            # Main RAG chatbot logic
├── api_server.py             # FastAPI server
├── requirements.txt          # Python dependencies
├── products_dataset_*.csv    # Product dataset
└── chroma_db/                # Vector database (auto-generated)
```

## Requirements

See `requirements.txt` for full list of dependencies.

## License

MIT License

## Author

Your Name


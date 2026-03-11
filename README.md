# AI Knowledge Chatbot with RAG

A context-aware chatbot powered by Retrieval-Augmented Generation (RAG) using LangChain and Streamlit.

## Features

- 🤖 Intelligent question answering using RAG
- 📚 Automatic Wikipedia knowledge base
- 💬 Conversation memory
- 🔍 Source document display
- 📊 Confidence scoring
- 🆓 No API keys required

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Initialize the System

```bash
python setup.py
```

This will:
- Download Wikipedia articles
- Create embeddings
- Build the vector database

### 3. Run the Chatbot

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501 in your browser.

## Project Structure

```
├── app/
│   └── streamlit_app.py      # Web interface
├── src/
│   ├── chatbot_memory.py     # Conversation memory
│   ├── dataset_downloader.py # Wikipedia downloader
│   ├── document_loader.py    # Document loading
│   ├── embeddings.py         # Text embeddings
│   ├── rag_pipeline.py       # RAG implementation
│   ├── text_splitter.py      # Text chunking
│   ├── utils.py              # Utilities
│   └── vector_store.py       # FAISS vector store
├── data/documents/           # Knowledge base
├── vectorstore/              # Vector database
├── setup.py                  # Setup script
└── requirements.txt          # Dependencies
```

## How It Works

1. **Document Retrieval**: Searches the vector database for relevant information
2. **Context Building**: Combines retrieved documents with conversation history
3. **Answer Generation**: Extracts and formats the most relevant answer
4. **Memory**: Maintains conversation context for follow-up questions

## Technologies

- **LangChain**: RAG framework
- **FAISS**: Vector similarity search
- **Sentence Transformers**: Text embeddings
- **Streamlit**: Web interface
- **Wikipedia**: Knowledge source

## Configuration

Adjust settings in the Streamlit sidebar:
- **Temperature**: Answer creativity (0.0-1.0)
- **Documents**: Number of sources to retrieve (1-10)
- **Memory Type**: Buffer or Summary

## Example Questions

- "What is machine learning?"
- "Explain neural networks"
- "What are cybersecurity threats?"
- "Tell me about Python programming"
- "What is deep learning?"

## Requirements

- Python 3.8+
- 2GB RAM minimum
- Internet connection (for initial setup)

## License

MIT License

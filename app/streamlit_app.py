"""
Streamlit Application
Web interface for the Context-Aware Chatbot
"""

import streamlit as st
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.document_loader import DocumentLoader
from src.text_splitter import TextChunker
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStoreManager
from src.chatbot_memory import ChatbotMemory
from src.rag_pipeline import RAGPipeline
from src.dataset_downloader import DatasetDownloader
from src.utils import load_environment, format_source_documents, calculate_confidence_score


# Page configuration
st.set_page_config(
    page_title="Context-Aware Knowledge Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .bot-message {
        background-color: #f5f5f5;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_chatbot():
    """Initialize chatbot components (cached)"""
    # Load environment
    load_environment()
    
    # Check and download dataset if needed
    downloader = DatasetDownloader()
    if not downloader.check_documents_exist():
        with st.spinner("📥 Downloading Wikipedia articles for knowledge base..."):
            dataset_ready = downloader.prepare_dataset()
            if not dataset_ready:
                st.error("Failed to download dataset. Please check your internet connection.")
                return None
    
    # Initialize components
    doc_loader = DocumentLoader()
    text_chunker = TextChunker(chunk_size=500, chunk_overlap=50)
    embedding_gen = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
    
    # Load or create vector store
    vector_store_manager = VectorStoreManager(
        embeddings=embedding_gen.get_embeddings(),
        persist_directory="vectorstore"
    )
    
    # Try to load existing vector store
    vector_store = vector_store_manager.load_vector_store()
    
    if vector_store is None:
        # Create new vector store
        st.info("Creating vector store from documents...")
        documents = doc_loader.load_all_documents()
        
        if not documents:
            st.error("No documents found! Please add documents to data/documents/")
            return None
        
        chunks = text_chunker.split_documents(documents)
        vector_store = vector_store_manager.create_vector_store(chunks)
        vector_store_manager.save_vector_store()
        st.success("Vector store created successfully!")
    
    return vector_store_manager


def main():
    """Main application"""
    
    # Header
    st.markdown('<h1 class="main-header">🤖 Context-Aware Knowledge Chatbot</h1>', unsafe_allow_html=True)
    st.markdown("### Powered by LangChain + RAG + HuggingFace (No API Key Required! 🎉)")
    st.info("💡 This chatbot uses free HuggingFace models - no OpenAI API key needed!")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model selection (HuggingFace models - free, no API key needed)
        model_name = st.selectbox(
            "Select Model",
            [
                "google/flan-t5-base",
                "google/flan-t5-large", 
                "microsoft/phi-2",
                "Simple Retrieval (No LLM)"
            ],
            index=0,
            help="Free HuggingFace models - no API key required!"
        )
        
        # Temperature
        temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)
        
        # Number of documents to retrieve
        k_docs = st.slider("Documents to Retrieve", 1, 5, 3)
        
        # Memory type
        memory_type = st.selectbox(
            "Memory Type",
            ["buffer", "summary"],
            index=0
        )
        
        st.divider()
        
        # Clear conversation button
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.memory = None
            st.rerun()
        
        st.divider()
        
        # Show source documents toggle
        show_sources = st.checkbox("Show Source Documents", value=True)
        show_confidence = st.checkbox("Show Confidence Score", value=True)
    
    # Initialize chatbot
    vector_store_manager = initialize_chatbot()
    
    if vector_store_manager is None:
        st.stop()
    
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "memory" not in st.session_state or st.session_state.memory is None:
        st.session_state.memory = ChatbotMemory(memory_type=memory_type)
    
    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = RAGPipeline(
            vector_store=vector_store_manager.vector_store,
            memory=st.session_state.memory.get_memory(),
            model_name=model_name,
            temperature=temperature,
            k=k_docs
        )
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            if message["role"] == "assistant" and "sources" in message:
                if show_sources and message["sources"]:
                    with st.expander("📚 View Source Documents"):
                        st.markdown(message["sources"])
                
                if show_confidence and "confidence" in message:
                    st.caption(f"Confidence Score: {message['confidence']}")
    
    # Chat input
    if prompt := st.chat_input("Ask me anything about the knowledge base..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Get response from RAG pipeline
                result = st.session_state.rag_pipeline.query(prompt)
                answer = result["answer"]
                source_docs = result["source_documents"]
                
                # Get documents with scores for confidence
                docs_with_scores = vector_store_manager.similarity_search_with_score(prompt, k=k_docs)
                confidence = calculate_confidence_score(docs_with_scores)
                
                # Format sources
                formatted_sources = format_source_documents(source_docs)
                
                # Display answer
                st.markdown(answer)
                
                # Display sources
                if show_sources and source_docs:
                    with st.expander("📚 View Source Documents"):
                        st.markdown(formatted_sources)
                
                # Display confidence
                if show_confidence:
                    st.caption(f"Confidence Score: {confidence}")
                
                # Add to chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": formatted_sources,
                    "confidence": confidence
                })
    
    # Footer
    st.divider()
    st.caption("Built with LangChain, FAISS, Sentence Transformers, and Streamlit")


if __name__ == "__main__":
    main()

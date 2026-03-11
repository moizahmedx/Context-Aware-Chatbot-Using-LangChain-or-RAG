"""
Setup Script
Initialize the project and create vector store
"""

import os
import sys

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.document_loader import DocumentLoader
from src.text_splitter import TextChunker
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStoreManager
from src.dataset_downloader import DatasetDownloader
from src.utils import initialize_directories, load_environment


def main():
    """Initialize the chatbot system"""
    print("=" * 50)
    print("Context-Aware Chatbot Setup")
    print("=" * 50)
    
    # Initialize directories
    print("\n1. Creating directories...")
    initialize_directories()
    
    # Load environment
    print("\n2. Loading environment...")
    api_key = load_environment()
    if not api_key:
        print("⚠️  Warning: OPENAI_API_KEY not set")
        print("Please create a .env file with your OpenAI API key")
    
    # Download dataset if needed
    print("\n3. Checking dataset...")
    downloader = DatasetDownloader()
    dataset_ready = downloader.prepare_dataset()
    
    if not dataset_ready:
        print("❌ Dataset preparation failed")
        print("Please check your internet connection and try again")
        return
    
    # Load documents
    print("\n4. Loading documents...")
    doc_loader = DocumentLoader()
    documents = doc_loader.load_all_documents()
    
    if not documents:
        print("❌ No documents found in data/documents/")
        print("Please add TXT or PDF files to data/documents/")
        return
    
    # Split documents
    print("\n5. Splitting documents into chunks...")
    text_chunker = TextChunker(chunk_size=500, chunk_overlap=50)
    chunks = text_chunker.split_documents(documents)
    
    # Create embeddings
    print("\n6. Initializing embeddings model...")
    embedding_gen = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
    
    # Create vector store
    print("\n7. Creating vector store...")
    vector_store_manager = VectorStoreManager(
        embeddings=embedding_gen.get_embeddings(),
        persist_directory="vectorstore"
    )
    vector_store = vector_store_manager.create_vector_store(chunks)
    
    # Save vector store
    print("\n8. Saving vector store...")
    vector_store_manager.save_vector_store()
    
    print("\n" + "=" * 50)
    print("✅ Setup completed successfully!")
    print("=" * 50)
    print("\nNext steps:")
    print("1. Set your OpenAI API key in .env file")
    print("2. Run: streamlit run app/streamlit_app.py")
    print("3. Open http://localhost:8501 in your browser")


if __name__ == "__main__":
    main()

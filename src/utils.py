"""
Utility Functions
Helper functions for the chatbot application
"""

import os
from dotenv import load_dotenv
from typing import List
from langchain_core.documents import Document


def load_environment():
    """Load environment variables from .env file"""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Warning: OPENAI_API_KEY not found in environment")
    return api_key


def format_source_documents(documents: List[Document]) -> str:
    """Format source documents for display"""
    if not documents:
        return "No source documents found."
    
    formatted = []
    for i, doc in enumerate(documents, 1):
        source = doc.metadata.get("source", "Unknown")
        content = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
        formatted.append(f"**Source {i}:** {source}\n{content}\n")
    
    return "\n".join(formatted)


def calculate_confidence_score(documents: List[tuple]) -> float:
    """
    Calculate confidence score based on document similarity scores
    documents: List of (Document, score) tuples
    """
    if not documents:
        return 0.0
    
    # FAISS returns L2 distance (lower is better)
    # Convert to confidence score (0-1 range)
    scores = [score for _, score in documents]
    avg_distance = sum(scores) / len(scores)
    
    # Normalize to 0-1 range (inverse relationship)
    confidence = max(0, 1 - (avg_distance / 2))
    return round(confidence, 2)


def initialize_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        "data/documents",
        "vectorstore",
        "src",
        "app",
        "notebooks"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("Directories initialized")

"""
Embeddings Module
Handles text embedding generation using Sentence Transformers
"""

from langchain_community.embeddings import HuggingFaceEmbeddings
from typing import List


class EmbeddingGenerator:
    """Generates embeddings for text using Sentence Transformers"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        print(f"Initialized embeddings with model: {model_name}")
    
    def get_embeddings(self):
        """Return the embeddings object for use in vector store"""
        return self.embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query text"""
        return self.embeddings.embed_query(text)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple documents"""
        return self.embeddings.embed_documents(texts)

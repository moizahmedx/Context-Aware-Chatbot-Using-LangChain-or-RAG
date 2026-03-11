"""
Vector Store Module
Manages FAISS vector database for document storage and retrieval
"""

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from typing import List, Optional
import os


class VectorStoreManager:
    """Manages FAISS vector store operations"""
    
    def __init__(self, embeddings, persist_directory: str = "vectorstore"):
        self.embeddings = embeddings
        self.persist_directory = persist_directory
        self.vector_store = None
    
    def create_vector_store(self, documents: List[Document]) -> FAISS:
        """Create a new FAISS vector store from documents"""
        print("Creating vector store...")
        self.vector_store = FAISS.from_documents(documents, self.embeddings)
        print(f"Vector store created with {len(documents)} documents")
        return self.vector_store
    
    def save_vector_store(self):
        """Save vector store to disk"""
        if self.vector_store:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.vector_store.save_local(self.persist_directory)
            print(f"Vector store saved to {self.persist_directory}")
    
    def load_vector_store(self) -> Optional[FAISS]:
        """Load vector store from disk"""
        try:
            self.vector_store = FAISS.load_local(
                self.persist_directory,
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            print(f"Vector store loaded from {self.persist_directory}")
            return self.vector_store
        except Exception as e:
            print(f"Error loading vector store: {e}")
            return None
    
    def similarity_search(self, query: str, k: int = 3) -> List[Document]:
        """Perform similarity search"""
        if self.vector_store:
            results = self.vector_store.similarity_search(query, k=k)
            return results
        return []
    
    def similarity_search_with_score(self, query: str, k: int = 3):
        """Perform similarity search with relevance scores"""
        if self.vector_store:
            results = self.vector_store.similarity_search_with_score(query, k=k)
            return results
        return []

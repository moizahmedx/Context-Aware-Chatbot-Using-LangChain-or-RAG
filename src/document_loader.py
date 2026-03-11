"""
Document Loader Module
Loads documents from various formats (TXT, PDF) using LangChain loaders
"""

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from typing import List
from langchain_core.documents import Document
import os
import glob


class DocumentLoader:
    """Handles loading documents from different sources"""
    
    def __init__(self, data_path: str = "data/documents"):
        self.data_path = data_path
    
    def load_text_files(self) -> List[Document]:
        """Load all text files from the documents directory"""
        documents = []
        txt_files = glob.glob(os.path.join(self.data_path, "*.txt"))
        
        for file_path in txt_files:
            try:
                # Try different encodings
                for encoding in ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']:
                    try:
                        loader = TextLoader(file_path, encoding=encoding)
                        docs = loader.load()
                        documents.extend(docs)
                        break
                    except UnicodeDecodeError:
                        continue
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                continue
        
        print(f"Loaded {len(documents)} text documents")
        return documents
    
    def load_pdf_files(self) -> List[Document]:
        """Load all PDF files from the documents directory"""
        documents = []
        pdf_files = glob.glob(os.path.join(self.data_path, "*.pdf"))
        
        for file_path in pdf_files:
            try:
                loader = PyPDFLoader(file_path)
                docs = loader.load()
                documents.extend(docs)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
                continue
        
        print(f"Loaded {len(documents)} PDF documents")
        return documents
    
    def load_all_documents(self) -> List[Document]:
        """Load all supported document types"""
        all_docs = []
        all_docs.extend(self.load_text_files())
        all_docs.extend(self.load_pdf_files())
        print(f"Total documents loaded: {len(all_docs)}")
        return all_docs

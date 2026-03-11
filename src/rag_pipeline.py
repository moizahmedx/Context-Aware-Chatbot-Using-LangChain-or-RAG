"""
RAG Pipeline Module
Implements Retrieval-Augmented Generation pipeline
"""

from typing import Dict, Optional
import re


class RAGPipeline:
    """Manages the RAG pipeline for question answering"""
    
    def __init__(
        self,
        vector_store,
        memory,
        model_name: str = "google/flan-t5-base",
        temperature: float = 0.7,
        k: int = 3
    ):
        self.vector_store = vector_store
        self.memory = memory
        self.k = k
        
        # Create retriever
        self.retriever = vector_store.as_retriever(
            search_kwargs={"k": k}
        )
        
        print(f"RAG Pipeline initialized with retrieval-based answering")
    
    def clean_text(self, text: str) -> str:
        """Clean text by removing wiki formatting and extra whitespace"""
        # Remove wiki section markers
        text = re.sub(r'={2,}.*?={2,}', '', text)
        # Remove multiple newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Remove leading/trailing whitespace
        text = text.strip()
        return text
    
    def format_docs(self, docs):
        """Format documents for context"""
        formatted = []
        for i, doc in enumerate(docs, 1):
            content = self.clean_text(doc.page_content)
            if content and len(content) > 50:  # Only include substantial content
                formatted.append(content)
        return "\n\n".join(formatted)
    
    def extract_relevant_answer(self, question: str, context: str) -> str:
        """
        Extract the most relevant answer from context based on the question.
        """
        if not context or len(context) < 20:
            return "I couldn't find relevant information to answer your question."
        
        question_lower = question.lower()
        
        # Split context into sentences
        sentences = []
        for para in context.split('\n\n'):
            # Split by sentence endings
            para_sentences = re.split(r'(?<=[.!?])\s+', para)
            for sent in para_sentences:
                sent = sent.strip()
                if len(sent) > 30:  # Ignore very short sentences
                    sentences.append(sent)
        
        if not sentences:
            return "I found some information but couldn't extract a clear answer."
        
        # Extract key question words
        stop_words = {'what', 'is', 'are', 'the', 'a', 'an', 'how', 'why', 'when', 'where', 
                      'who', 'which', 'can', 'you', 'tell', 'me', 'about', 'explain', 
                      'describe', 'do', 'does', 'did', 'will', 'would', 'could', 'should'}
        question_words = [w.lower() for w in re.findall(r'\b\w+\b', question) 
                         if w.lower() not in stop_words and len(w) > 2]
        
        # Score sentences
        scored_sentences = []
        for sentence in sentences:
            sentence_lower = sentence.lower()
            score = 0
            
            # Count keyword matches
            for word in question_words:
                if word in sentence_lower:
                    # Give more weight to exact word matches
                    score += 3
                    # Bonus if word appears multiple times
                    score += sentence_lower.count(word) - 1
            
            # Bonus for definition patterns
            if any(pattern in sentence_lower for pattern in [' is ', ' are ', ' refers to ', ' means ', ' defined as ']):
                score += 2
            
            # Bonus for sentences with numbers/facts
            if re.search(r'\d+', sentence):
                score += 1
            
            # Penalty for very short sentences
            if len(sentence) < 50:
                score -= 1
            
            if score > 0:
                scored_sentences.append((score, sentence))
        
        if not scored_sentences:
            # Return first few substantial sentences
            return ". ".join(sentences[:3]) + "."
        
        # Sort by score
        scored_sentences.sort(reverse=True, key=lambda x: x[0])
        
        # Build answer from top sentences
        answer_parts = []
        total_length = 0
        max_length = 600
        
        for score, sentence in scored_sentences[:6]:
            if total_length + len(sentence) < max_length:
                if sentence not in answer_parts:
                    answer_parts.append(sentence)
                    total_length += len(sentence)
            else:
                break
        
        if answer_parts:
            answer = " ".join(answer_parts)
            # Ensure proper ending
            if not answer.endswith(('.', '!', '?')):
                answer += "."
            return answer
        
        return "I found relevant information but couldn't formulate a clear answer. Please try rephrasing your question."
    
    def query(self, question: str) -> Dict:
        """
        Process a question through the RAG pipeline
        Returns answer and source documents
        """
        try:
            # Get relevant documents
            source_docs = self.retriever.invoke(question)
            
            if not source_docs:
                return {
                    "answer": "I couldn't find any relevant information to answer your question. Try asking about artificial intelligence, neural networks, cybersecurity, Python programming, or data science.",
                    "source_documents": [],
                    "question": question
                }
            
            # Format and clean context
            context = self.format_docs(source_docs)
            
            if not context or len(context) < 50:
                return {
                    "answer": "I found some documents but they don't contain enough information to answer your question.",
                    "source_documents": source_docs,
                    "question": question
                }
            
            # Extract relevant answer
            answer = self.extract_relevant_answer(question, context)
            
            # Save to memory
            if hasattr(self.memory, 'add_message'):
                self.memory.add_message(question, answer)
            
            return {
                "answer": answer,
                "source_documents": source_docs,
                "question": question
            }
            
        except Exception as e:
            print(f"Error in RAG pipeline: {e}")
            import traceback
            traceback.print_exc()
            return {
                "answer": "I encountered an error while processing your question. Please try again with a different question.",
                "source_documents": [],
                "question": question
            }
    
    def get_relevant_documents(self, query: str):
        """Retrieve relevant documents without generating answer"""
        return self.retriever.invoke(query)

"""
Chatbot Memory Module
Manages conversation history and context
"""

from typing import Dict, List


class ChatbotMemory:
    """Manages conversation memory for context-aware responses"""
    
    def __init__(self, memory_type: str = "buffer", llm=None):
        self.memory_type = memory_type
        self.chat_history = []
        print(f"Initialized {memory_type} memory")
    
    def get_memory(self):
        """Return the memory object (chat history)"""
        return self.chat_history
    
    def add_message(self, user_input: str, ai_response: str):
        """Add a conversation turn to memory"""
        self.chat_history.append({
            "role": "user",
            "content": user_input
        })
        self.chat_history.append({
            "role": "assistant",
            "content": ai_response
        })
    
    def get_chat_history(self) -> List:
        """Retrieve chat history"""
        return self.chat_history
    
    def clear_memory(self):
        """Clear conversation history"""
        self.chat_history = []
        print("Memory cleared")
    
    def get_formatted_history(self) -> str:
        """Get formatted chat history as string"""
        formatted = []
        for msg in self.chat_history:
            role = "Human" if msg["role"] == "user" else "AI"
            formatted.append(f"{role}: {msg['content']}")
        return "\n".join(formatted)

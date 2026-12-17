import os  # lets Python read settings from your computer

# model that turns text into numbers (embeddings)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
# model that writes the answers
AI_MODEL = os.getenv("AI_MODEL", "gemini-3.5-flash-lite")
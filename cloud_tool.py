import google.generativeai as genai          # Google's Gemini library
from const import AI_MODEL, EMBEDDING_MODEL  # model names from const.py


# sets up the model that answers questions
def create_model_config():
    generation_config = {
        "temperature": 0.2,         # how varied the answers are
        "top_p": 0.95,              # limits word choice by probability
        "top_k": 40,                # considers only the 40 likeliest words
        "max_output_tokens": 8192,  # maximum answer length
    }
    return genai.GenerativeModel(
        model_name=AI_MODEL,
        generation_config=generation_config,
    )


# turns a chunk of PDF text into numbers
def create_embedding(text):
    try:
        return genai.embed_content(
            model=EMBEDDING_MODEL,
            content=text,
            task_type="retrieval_document",  # this text is from a document
        )
    except Exception as e:  # show a clear message if the call fails
        raise ValueError(f"Error creating embedding: {e}")
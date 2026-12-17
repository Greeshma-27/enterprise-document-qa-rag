import pandas as pd                  # tables
import numpy as np                   # maths on lists of numbers
import google.generativeai as genai  # Google's Gemini library
from const import EMBEDDING_MODEL


# finds the 3 chunks closest in meaning to the question
def find_relevant_content(query, df, top_k=3):
    """Find the chunks most similar to the question."""
    try:
        # turn the question into numbers
        result = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=query,
            task_type="retrieval_query",  # this text is a question
        )
        q = np.array(result["embedding"])

        similarities = []  # one score per chunk
        for _, row in df.iterrows():  # go through every chunk
            d = np.array(row["Embedding"])
            # cosine similarity: higher means closer in meaning
            score = np.dot(d, q) / (np.linalg.norm(d) * np.linalg.norm(q))
            similarities.append(score)

        scored = df.copy()  # keep the original table unchanged
        scored["similarity"] = similarities
        # sort by score and keep the best ones
        return scored.sort_values("similarity", ascending=False).head(top_k)
    except Exception as e:
        raise ValueError(f"Error finding relevant content: {e}")



# puts each chunk, its embedding and page number into a table
# puts each chunk, its embedding and page number into a table
def create_dataframe(content_and_embeddings):
    return pd.DataFrame([
        {"Text": item["text"], "Embedding": item["embedding"], "Page": item["page"]}
        for item in content_and_embeddings
    ])
import os                             # deletes the temporary file
import tempfile                       # creates a temporary file
from datetime import datetime         # date and time

import pandas as pd                   # creates the CSV log
import streamlit as st                # web page
import google.generativeai as genai   # Google's Gemini library
from langchain_community.document_loaders import PyPDFLoader        # reads PDFs
from langchain_text_splitters import RecursiveCharacterTextSplitter # cuts text

from cloud_tool import create_embedding, create_model_config  # our file
from utils import create_dataframe, find_relevant_content     # our file

NOT_FOUND = "could not find this in the document"
import re
from langchain_core.documents import Document


# builds chunks from whole sentences
def split_into_chunks(pages, size=1000):
    chunks = []
    for page in pages:
        text = re.sub(r"(?<=[a-z])-[ \t]*\n\s*(?=[a-z])", "", page.page_content)  # rejoin split words
        text = " ".join(text.split())  # remove line breaks
        sentences = re.split(r"(?<!e\.g\.)(?<!i\.e\.)(?<!\s\d\.)(?<=[.!?])\s+(?=[A-Z0-9(•])|\s+(?=•)", text)
        current = ""
        for sentence in sentences:
            if current and len(current) + len(sentence) > size:
                chunks.append(Document(page_content=current, metadata=page.metadata))
                current = ""
            current = f"{current} {sentence}".strip()
        if current:
            chunks.append(Document(page_content=current, metadata=page.metadata))
    return chunks

st.set_page_config(page_title="EDoc RAG Chatbot", layout="wide")

# values to remember, because Streamlit reruns the script after each action
if "messages" not in st.session_state:
    st.session_state.messages = []          # chat history
if "df" not in st.session_state:
    st.session_state.df = None              # chunks, embeddings, pages
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False  # is the PDF ready?
if "log" not in st.session_state:
    st.session_state.log = []               # Q&A record for review

# page styling and header banner
st.markdown("""
<style>
.block-container { max-width: 900px; padding-top: 4.5rem; }
.header {
    background: linear-gradient(90deg, #0F2A4A, #1F4E8C);
    padding: 24px 28px;
    border-radius: 12px;
    margin-bottom: 20px;
}
.header h1 { color: white; font-size: 1.8rem; margin: 0; padding: 0; }
.header p { color: #D6E4F5; margin: 6px 0 0 0; }
[data-testid="stChatMessage"] {
    background: white;
    border: 1px solid #DDE3EC;
    border-radius: 10px;
    padding: 16px;
}
.stButton button, .stDownloadButton button { border-radius: 8px; width: 100%; }
</style>
<div class="header">
    <h1>Enterprise Document Q&amp;A</h1>
    <p>Ask questions about your PDF and check the source pages.</p>
</div>
""", unsafe_allow_html=True)
# empty space under the banner for the Clear Chat button
clear_slot = st.empty()
# left sidebar
with st.sidebar:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except Exception:
        api_key = ""
        st.warning("Add GEMINI_API_KEY to .streamlit/secrets.toml")

    if api_key:
        genai.configure(api_key=api_key, transport="rest")

    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded_file is not None and st.button("Process PDF"):
        with st.spinner("Processing PDF..."):
            # temporary copy, because the PDF loader needs a file path
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                pdf_path = tmp.name
            try:
                documents = PyPDFLoader(pdf_path).load()
                texts = split_into_chunks(documents)
                st.info(f"Split PDF into {len(texts)} chunks")

                # one embedding and page number for each chunk
                items = []
                for doc in texts:
                    result = create_embedding(doc.page_content)
                    items.append({
                        "text": doc.page_content,
                        "embedding": result["embedding"],
                        "page": doc.metadata["page"] + 1,  # pages start at 0
                    })

                st.session_state.df = create_dataframe(items)
                st.session_state.pdf_processed = True
            except Exception as e:
                st.error(f"Error processing PDF: {e}")
            finally:
                os.unlink(pdf_path)

    if st.session_state.pdf_processed:
        st.success("PDF is ready for questions!")
    else:
        st.info("Upload and process a PDF first.")


# RAG: retrieve chunks, add them to the prompt, generate the answer
def answer_question_with_rag(query, df):
    chunks = find_relevant_content(query, df, top_k=5)
    context = "\n\n---\n\n".join(chunks["Text"].tolist())

    prompt = f"""
    You are an intelligent and professional assistant specializing in analyzing PDF documents, particularly resumes and structured documents, or any kind of documents.
    Your task is to read the following context and accurately answer the question provided, using only the information contained in the context.

    Please be clear, concise, and relevant in your response — as if you're an experienced HR professional or document reviewer.

    CONTEXT:
    {context}

    QUESTION:
    {query}

    ANSWER:
    """
    response = create_model_config().generate_content(
        prompt, request_options={"timeout": 60})

    sources = chunks[["Text", "similarity", "Page"]].to_dict("records")
    return {"answer": response.text, "sources": sources}

# guide shown until a PDF is processed
if not st.session_state.pdf_processed:
    steps = [("1. Upload", "Choose a PDF in the sidebar."),
             ("2. Process", "Click Process PDF."),
             ("3. Ask", "Type your question below.")]
    for column, (title, text) in zip(st.columns(3), steps):
        with column.container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)



# show earlier messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# runs when a question is typed
if query := st.chat_input("Ask a question about the uploaded PDF"):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        sources = []
        if not st.session_state.pdf_processed:
            answer = "Please upload and process a PDF first."
            st.write(answer)
        else:
            try:
                with st.spinner("Thinking..."):
                    result = answer_question_with_rag(query, st.session_state.df)
                answer = result["answer"]
                if NOT_FOUND not in answer.lower():
                    sources = result["sources"]
            except Exception as e:
                answer = f"Could not get an answer: {e}"
            st.write(answer)

            # show sources only when an answer was found
            if sources:
                with st.expander("View source passages"):
                    for i, c in enumerate(sources):
                        st.markdown(f"**Passage {i+1}** (Page {c['Page']}, "
                                    f"Similarity: {c['similarity']:.4f})")
                        st.write(c["Text"])
                        st.divider()

            # record for review
            st.session_state.log.append({
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "question": query,
                "answer": answer,
                "pages": ", ".join(str(p) for p in sorted({c["Page"] for c in sources})),
            })

    st.session_state.messages.append({"role": "assistant", "content": answer})

# download button, placed last so it includes the newest answer
if st.session_state.log:
    st.sidebar.download_button(
        "Download Q&A log",
        pd.DataFrame(st.session_state.log).to_csv(index=False).encode("utf-8-sig"),
        file_name="qa_log.csv",
        mime="text/csv",
    )

# runs after the chat, but the button appears under the banner
if st.session_state.messages:
    col1, col2 = clear_slot.columns([6, 1])
    with col2:
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()
# centred footer with a thin line above
st.markdown(
    f"""
    <div style="text-align:center; margin-top:48px; padding-top:14px;
                border-top:1px solid #DDE3EC; color:#8A94A6; font-size:0.8rem;">
        Enterprise Document Q&amp;A 
        © {datetime.now().year}
    </div>
    """,
    unsafe_allow_html=True,
)
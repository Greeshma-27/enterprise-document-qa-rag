# Enterprise Document Q&A (RAG)

A Streamlit application that lets users ask natural-language questions about a PDF and inspect the source pages used to generate each answer.

Built with Python, Streamlit, LangChain, and Google Gemini, this project demonstrates a document-grounded question-answering workflow using Retrieval-Augmented Generation (RAG).
 
<p align="center">
  <img src="./Screenshot.webp" alt="Enterprise Document Q&A" width="850">
</p>

## Contents
- [Features](#features)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Setup](#setup)
- [How to use](#how-to-use)


## Features
- Upload a PDF and ask questions about it
- Retrieval based on meaning, using embeddings and cosine similarity
- Source passages with page numbers and similarity scores
- Prompt rules that tell the model to answer from the document and say when it cannot
- Downloadable Q&A log (time, question, answer, pages) for review
- Clear Chat button and a custom theme

## How it works
This project uses **Retrieval-Augmented Generation (RAG)**: find the relevant text first, then ask the model to answer from it.

```mermaid
flowchart LR
    A[PDF] --> B[Sentence-based chunks]
    B --> C[Embeddings]
    D[Question] --> E[Question embedding]
    C --> F[Top 5 similar chunks]
    E --> F
    F --> G[Gemini]
    D --> G
    G --> H[Answer and source pages]
```

1. **Load:** LangChain's `PyPDFLoader` reads the PDF page by page.
2. **Chunk:** text is grouped into whole sentences, up to about 1,000 characters.
3. **Embed:** each chunk is turned into a list of numbers that represents its meaning.
4. **Retrieve:** the question is embedded and compared with every chunk.
5. **Generate:** the 5 closest chunks and the question are sent to Gemini.

## Tech stack
| Tool | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Web interface |
| LangChain | PDF loading and document objects |
| Google Gemini | Embeddings and answers |
| Pandas | Stores chunks and the Q&A log |
| NumPy | Similarity calculation |
| pypdf | PDF text extraction |

## Project structure
```
.
├── app.py               # Interface, chunking, RAG flow, Q&A log
├── cloud_tool.py        # Gemini model and document embeddings
├── utils.py             # Similarity search
├── const.py             # Model names
├── requirements.txt     # Libraries
└── .streamlit/
    └── config.toml      # Theme colours
```

## Setup
You need Python and a Gemini API key from Google AI Studio.

```bash
git clone https://github.com/Greeshma-27/enterprise-document-qa-rag.git
cd enterprise-document-qa-rag
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your-key-here"
```

Run the app:

```bash
streamlit run app.py
```

Never commit `secrets.toml`.

## How to use
1. Upload a PDF in the sidebar.
2. Click **Process PDF**.
3. Type a question.
4. Open **View source passages** to check the answer.
5. Click **Download Q&A log** to save the record.

## Author
**Mateti Greeshma** - [GitHub](https://github.com/Greeshma-27)


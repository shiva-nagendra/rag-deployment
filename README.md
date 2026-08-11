# RAG AI Assistant

A Retrieval-Augmented Generation application for asking questions about uploaded documents.

The application retrieves relevant document content and uses it as context for generating answers, helping keep responses grounded in the provided documents.

## Tech Stack

- Python
- LangChain
- FastAPI
- Streamlit
- Hugging Face
- Docker

## How It Works

1. Documents are loaded into the application.
2. The documents are processed and split into smaller chunks.
3. Chunks are converted into vector embeddings.
4. Relevant chunks are retrieved based on the user's question.
5. The retrieved context is passed to the language model.
6. The application generates an answer using the retrieved information.

## Project Structure

```text
rag-deployment/
├── main.py
├── frontend.py
├── requirements.txt
├── Dockerfile
├── compose.yml
├── .env.example
└── README.md

#Capstone project
#FASTAPI RAG API

from fastapi import FastAPI
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline

from dotenv import load_dotenv
import os

from fastapi import UploadFile, File

load_dotenv()

#API
app = FastAPI()

class QueryRequest(BaseModel):
    query:str

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

#Embedding Model
emb_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db_path = "./chroma_db"



vector_db = Chroma(
        persist_directory=db_path,
        embedding_function=emb_model
    )

print("Vector_db created")


pipe = pipeline(
    "text2text-generation",
    model="google/flan-t5-small",
    max_new_tokens=120
)

llm = HuggingFacePipeline(
    pipeline=pipe
)

#API
@app.post("/predict")

async def predict(req: QueryRequest):
    query = req.query

    #retriever
    retriever = vector_db.as_retriever(
    search_kwargs={"k":3}
    )

    retrieved_docs = retriever.invoke(query)
    if not retrieved_docs:
        return {
            "question": query,
            "answer": "No documents uploaded yet."
        }

    context = "\n".join(
        doc.page_content for doc in retrieved_docs
    )

#prompt
    prompt = f"""

Answer only using the context below.

Context: 
{context}

Question:
{query}

Answer:
"""
    #Generate
    answer = llm.invoke(prompt)

    #json response
    return{
        "question": query,
        "answer": answer
    }

@app.get("/health")
def health():
    return {"status":"healthy"}

@app.post("/upload")

async def upload_pdf(file: UploadFile = File(...)):
    pdf_path = f"./temp_{file.filename}"

    with open(pdf_path, "wb") as f:
        content = await file.read()
        f.write(content)

    loader = PyPDFLoader(pdf_path)

    docs = loader.load()

    chunks = splitter.split_documents(docs)

    vector_db.add_documents(chunks)

    os.remove(pdf_path)

    return{
        "message":"PDF uploaded successfully",
        "chunks_added" : len(chunks)
    }






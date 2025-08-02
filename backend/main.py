# backend/main.py
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import uvicorn, json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from pathlib import Path

# Load preprocessed Q&A data
qa_data = json.loads(Path("data/cleaned_qa.json").read_text(encoding="utf-8"))

# Initialize semantic model & FAISS index
model = SentenceTransformer('all-MiniLM-L6-v2')
questions = [item["question"] for item in qa_data]
answers = [item["answer"] for item in qa_data]
embeddings = model.encode(questions, convert_to_numpy=True)
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# FastAPI app setup
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Helper: semantic search
def search_answer(query, k=1):
    q_emb = model.encode([query], convert_to_numpy=True)
    D, I = index.search(q_emb, k)
    return answers[I[0][0]]

@app.get("/")
async def home():
    return HTMLResponse(Path("frontend/index.html").read_text(encoding="utf-8"))

@app.websocket("/chat")
async def chat(websocket: WebSocket):
    await websocket.accept()
    while True:
        query = await websocket.receive_text()
        answer = search_answer(query)
        await websocket.send_text(answer)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

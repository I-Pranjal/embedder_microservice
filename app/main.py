from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.utils.embedder import get_embeddings

app = FastAPI()

class EmbeddingRequest(BaseModel):
    chunks: list[str]

@app.post("/embed")
async def embed_text(req: EmbeddingRequest):
    try:
        vectors = get_embeddings(req.chunks)
        return {"embeddings": vectors}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    
@app.get("/")
async def root():
    return {"message": "Welcome to the Embedding API. Use the /embed endpoint to get embeddings."}

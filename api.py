# api.py
import os
import re
from typing import Optional, List

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer

# ---------- Chemins absolus ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'   # Vous pouvez changer pour un modèle plus léger si besoin

print("Chargement du modèle d'embedding...")
model = SentenceTransformer(MODEL_NAME)

print("Connexion à la base ChromaDB...")
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_collection("syscohada")
print("✅ Base prête.")

# ---------- Création de l'application FastAPI ----------
app = FastAPI(
    title="SYSCOHADA API",
    description="API de recherche sémantique dans l'AUDCIF et le guide d'application SYSCOHADA",
    version="1.0.0"
)

# Autoriser les requêtes depuis n'importe quelle origine
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Modèles de réponse ----------
class SearchResult(BaseModel):
    id: str
    distance: float
    document: str
    metadata: dict

class SearchResponse(BaseModel):
    results: List[SearchResult]

# ---------- Fonctions de recherche ----------
def extract_application_number(query: str) -> Optional[str]:
    patterns = [
        r'application\s*(\d+)',
        r'app\s*(\d+)',
        r'application\s+n[°o]\s*(\d+)',
    ]
    for pat in patterns:
        match = re.search(pat, query, re.IGNORECASE)
        if match:
            return match.group(1)
    return None

@app.get("/search", response_model=SearchResponse)
def search(query: str = Query(..., description="Question de l'utilisateur"), n_results: int = 5):
    app_num = extract_application_number(query)
    query_emb = model.encode([query]).tolist()

    if app_num:
        # Recherche avec filtre sur l'application
        results = collection.query(
            query_embeddings=query_emb,
            n_results=n_results * 2,
            where={"application": app_num},
            include=["documents", "metadatas", "distances"]
        )
    else:
        # Recherche sémantique normale
        results = collection.query(
            query_embeddings=query_emb,
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )

    formatted = []
    for i in range(len(results['ids'][0])):
        formatted.append(SearchResult(
            id=results['ids'][0][i],
            distance=results['distances'][0][i],
            document=results['documents'][0][i],
            metadata=results['metadatas'][0][i]
        ))

    if app_num:
        # Trier par distance (plus proche d'abord) et limiter
        formatted.sort(key=lambda x: x.distance)
        formatted = formatted[:n_results]

    return SearchResponse(results=formatted)

@app.get("/health")
def health():
    return {"status": "ok"}
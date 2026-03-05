#!/usr/bin/env bash
# build.sh – Télécharge le modèle d'embedding pendant la phase de build

echo "=== Téléchargement du modèle d'embedding ==="
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')"
echo "=== Modèle prêt ==="
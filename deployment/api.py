import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import torch
from PIL import Image
import io

from preprocessing.face_preprocess import preprocess_face
from models.embedding_model import get_embedding, embedding_model
from models.forgery_classifier import ForgeryClassifier
from models.siamese_model import SiameseNetwork

app = FastAPI()

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load models
base_dir = os.path.dirname(os.path.dirname(__file__))
forgery_model_path = os.path.join(base_dir, "models", "forgery_classifier.pth")
siamese_model_path = os.path.join(base_dir, "models", "siamese_model.pth")

forgery_model = ForgeryClassifier().to(device)
forgery_model.load_state_dict(torch.load(forgery_model_path, map_location=device))
forgery_model.eval()

siamese_model = SiameseNetwork(embedding_model).to(device)
siamese_model.load_state_dict(torch.load(siamese_model_path, map_location=device))
siamese_model.eval()

# ✅ Synchronous image loader
def tensor_from_upload(file: UploadFile):
    try:
        contents = file.file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        return preprocess_face(image)  # ✅ now passing a PIL image
    except Exception as e:
        print(f"Error loading image: {e}")
        return None

@app.post("/verify")
def verify(file1: UploadFile = File(...), file2: UploadFile = File(...)):
    print (file1 , file2)
    face1 = tensor_from_upload(file1)
    face2 = tensor_from_upload(file2)

    if face1 is None or face2 is None:
        return JSONResponse(content={"error": "Face not detected in one or both images"}, status_code=400)

    match_score = siamese_model(face1.unsqueeze(0).to(device), face2.unsqueeze(0).to(device)).item()
    is_match = match_score > 0.8

    liveness1 = forgery_model(face1.unsqueeze(0).to(device)).item()
    liveness2 = forgery_model(face2.unsqueeze(0).to(device)).item()
    liveness_score = (liveness1 + liveness2) / 2
    authenticity = "Real" if liveness_score > 0.5 else "Manipulated"

    print(f"Match Score: {match_score:.3f}, Liveness: {liveness_score:.3f}")

    return {
        "match_score": round(match_score, 3),
        "match": is_match,
        "liveness_score": round(liveness_score, 3),
        "authenticity": authenticity
    }

@app.get("/health")
def health():
    return {"status": "ok"}
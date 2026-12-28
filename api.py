
import torch
import numpy as np
import io
import json

from PIL import Image
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from src.GalaxyCNN_v2 import GalaxyCNNv2

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Galaxy AI API",
    version="2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Cihaz secimi
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# CNN V2 modelini yukle
model = GalaxyCNNv2().to(device)

model.load_state_dict(
    torch.load(
        BASE_DIR / "best_galaxy_model_v2.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("CNN V2 modeli yuklendi.")
print("Kullanilan cihaz:", device)


@app.get("/")
def home():
    return {
        "Mesaj": "Galaxy API calisiyor",
        "model": "CNN V2",
        "device": str(device)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    contents = await file.read()

    try:
        image = Image.open(io.BytesIO(contents))
        image = image.convert("RGB")
        image = image.resize((69, 69))

    except (OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Gecersiz goruntu"
        )

    # Goruntu on isleme
    image = np.array(image).astype(np.float32)
    image = image / 255.0

    image = torch.from_numpy(image)
    image = image.permute(2, 0, 1)
    image = image.unsqueeze(0)
    image = image.to(device)

    # Tahmin
    with torch.no_grad():

        outputs = model(image)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

    return {
        "class_id": predicted.item(),
        "confidence": float(confidence.item() * 100),
        "probabilities": probabilities[0].cpu().tolist()
    }


@app.get("/metrics")
def get_metrics():

    metrics_path = (
        BASE_DIR / "results" / "metrics_v2.json"
    )

    if not metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Performans dosyasi bulunamadi"
        )

    with open(
        metrics_path,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)

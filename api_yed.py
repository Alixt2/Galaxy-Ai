import torch
import numpy as np
import io
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from src.GalaxyCNN import GalaxyCNN
from fastapi.middleware.cors import CORSMiddleware
import json
from pathlib import Path

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = GalaxyCNN()

model.load_state_dict(
    torch.load(
        "best_galaxy_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

@app.get("/")

def home():
    return {"Mesaj" : "Galaxy API calisiyor"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    contents = await file.read()

    try:
        image = Image.open(io.BytesIO(contents))
        image = image.convert("RGB")
        image = image.resize((69,69))

    except (OSError,ValueError):
        raise HTTPException(
            status_code=400,
            detail="Geçersiz görüntü"
        )
    image = np.array(image).astype(np.float32)
    image = image/ 255.0

    image = torch.from_numpy(image)
    image = image.permute(2, 0, 1)
    image = image.unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(
            probabilities, dim = 1
        )

    return{
        "class_id": predicted.item(),
        "confidence": float(confidence.item()* 100),
        "probabilities": probabilities[0].tolist()
    }

@app.get("/metrics")
def get_metrics():
    metrics_path = Path(__file__).parent / "metrics.json"

    if not metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Performans dosyası bulunamadı"
        )

    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)
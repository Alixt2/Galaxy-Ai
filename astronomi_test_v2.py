
import h5py
import torch
import numpy as np
import matplotlib.pyplot as plt
import json

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.GalaxyCNN_v2 import GalaxyCNNv2

Path("results").mkdir(exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Kullanilan cihaz:", device)

# Veri setini yukle
with h5py.File("data/datasets/Galaxy10.h5", "r") as f:
    images = f["images"][:]
    labels = f["ans"][:]

# Egitimdeki veri ayrimini aynen uygula
_, x_remaining, _, y_remaining = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

_, x_test, _, y_test = train_test_split(
    x_remaining,
    y_remaining,
    test_size=0.5,
    random_state=42,
    stratify=y_remaining
)

print("Test goruntu sayisi:", len(x_test))

# Veri on isleme
x_test = torch.from_numpy(
    x_test.astype(np.float32) / 255.0
).permute(0, 3, 1, 2)

y_test = torch.tensor(y_test, dtype=torch.long)

test_dataset = TensorDataset(x_test, y_test)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# Kaydedilen en iyi V2 modelini yukle
model = GalaxyCNNv2().to(device)

model.load_state_dict(
    torch.load(
        "best_galaxy_model_v2.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

true_labels = []
predicted_labels = []

# Bagimsiz test
with torch.no_grad():
    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        true_labels.extend(labels.tolist())
        predicted_labels.extend(
            predictions.cpu().tolist()
        )

# Performans metrikleri
report = classification_report(
    true_labels,
    predicted_labels,
    labels=list(range(10)),
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(
    true_labels,
    predicted_labels,
    labels=list(range(10))
)

metrics = {
    "accuracy": float(
        accuracy_score(true_labels, predicted_labels)
    ),
    "precision": report["macro avg"]["precision"],
    "recall": report["macro avg"]["recall"],
    "f1_score": report["macro avg"]["f1-score"],
    "confusion_matrix": matrix.tolist(),
    "classification_report": report
}

# Sonuclari kaydet
with open(
    "results/metrics_v2.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=4)

# Terminal sonuclari
print("\n--- V2 TEST SONUCLARI ---")

print(f"Accuracy: %{metrics['accuracy'] * 100:.2f}")
print(f"Precision: %{metrics['precision'] * 100:.2f}")
print(f"Recall: %{metrics['recall'] * 100:.2f}")
print(f"Macro F1: %{metrics['f1_score'] * 100:.2f}")

print("\nSinif bazli performans:")

print(classification_report(
    true_labels,
    predicted_labels,
    labels=list(range(10)),
    zero_division=0
))

# Karisiklik matrisi
fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=list(range(10))
).plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("CNN V2 - Bagimsiz Test Karisiklik Matrisi")
plt.xlabel("Tahmin edilen sinif")
plt.ylabel("Gercek sinif")
plt.tight_layout()

plt.savefig(
    "results/confusion_matrix_v2.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nPerformans verileri kaydedildi.")
plt.show()

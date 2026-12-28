import h5py
import matplotlib.pyplot as plt
import torch
import numpy as np
import sklearn
from src import GalaxyDataSet
from src import GalaxyCNN as GC
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
import json
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

from sklearn.model_selection import train_test_split


with h5py.File("data/datasets/Galaxy10.h5", "r") as fo:
    images = fo["images"][:]
    labels = fo["ans"][:]


_, x_remaining, _, y_remaining = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)


_, x_val, _, y_val = train_test_split(
    x_remaining,
    y_remaining,
    test_size=0.5,
    random_state=42,
    stratify=y_remaining
)


val_dataset = GalaxyDataSet.GalaxyDataset(x_val, y_val)

val_loader = torch.utils.data.DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = GC.GalaxyCNN().to(device)

model.load_state_dict(
    torch.load(
        "best_galaxy_model.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

true_labels = []
predicted_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        true_labels.extend(labels.cpu().tolist())
        predicted_labels.extend(predictions.cpu().tolist())


ConfusionMatrixDisplay.from_predictions(
    true_labels,
    predicted_labels,
    labels=list(range(10)),
    cmap="Blues",
    values_format="d"
)

plt.title("Test Kümesi — Karışıklık Matrisi")
plt.xlabel("Tahmin edilen sınıf")
plt.ylabel("Gerçek sınıf")
plt.tight_layout()
plt.show()


print(
    classification_report(
        true_labels,
        predicted_labels,
        labels=list(range(10)),
        zero_division=0
    )
)

matrix = confusion_matrix(
    true_labels,
    predicted_labels,
    labels=list(range(10))
)

report = classification_report(
    true_labels,
    predicted_labels,
    labels=list(range(10)),
    output_dict=True,
    zero_division=0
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

with open("metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print("Performans verileri kaydedildi.")
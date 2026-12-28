
import h5py
import torch
import json
import matplotlib.pyplot as plt

from pathlib import Path
from src import GalaxyDataSet
from src import GalaxyCNN as GC

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Sonuc klasoru
Path("results").mkdir(exist_ok=True)

# Veri setini yukle
with h5py.File("data/datasets/Galaxy10.h5", "r") as fo:
    images = fo["images"][:]
    labels = fo["ans"][:]

# %80 egitim, %20 kalan veri
_, x_remaining, _, y_remaining = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# %10 dogrulama, %10 bagimsiz test
_, x_test, _, y_test = train_test_split(
    x_remaining,
    y_remaining,
    test_size=0.5,
    random_state=42,
    stratify=y_remaining
)

print("Test goruntu sayisi:", len(x_test))

test_dataset = GalaxyDataSet.GalaxyDataset(
    x_test, y_test
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Kullanilan cihaz:", device)

# Eski CNN modelini yukle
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

# Modeli bagimsiz test kumesinde degerlendir
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        true_labels.extend(labels.cpu().tolist())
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
    "model": "CNN V1",
    "accuracy": float(
        accuracy_score(true_labels, predicted_labels)
    ),
    "precision": report["macro avg"]["precision"],
    "recall": report["macro avg"]["recall"],
    "f1_score": report["macro avg"]["f1-score"],
    "confusion_matrix": matrix.tolist(),
    "classification_report": report
}

# JSON dosyasina kaydet
with open(
    "results/cnn_v1_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=4)

print("\nCNN V1 - Bagimsiz Test Sonuclari")
print("-" * 40)

print(f"Accuracy: %{metrics['accuracy'] * 100:.2f}")
print(f"Precision: %{metrics['precision'] * 100:.2f}")
print(f"Recall: %{metrics['recall'] * 100:.2f}")
print(f"Macro F1: %{metrics['f1_score'] * 100:.2f}")

print(
    classification_report(
        true_labels,
        predicted_labels,
        labels=list(range(10)),
        zero_division=0
    )
)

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

plt.title("CNN V1 - Bagimsiz Test Karisiklik Matrisi")
plt.xlabel("Tahmin edilen sinif")
plt.ylabel("Gercek sinif")
plt.tight_layout()

# Grafigi gostermeden once kaydet
plt.savefig(
    "results/cnn_v1_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nPerformans verileri ve grafik kaydedildi.")

plt.show()

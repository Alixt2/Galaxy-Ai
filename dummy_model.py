
import h5py
import numpy as np
import matplotlib.pyplot as plt
import json

from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

Path("results").mkdir(exist_ok=True)

# Veri setini oku
with h5py.File("data/datasets/Galaxy10.h5", "r") as f:
    labels = f["ans"][:]

# Dummy model goruntu ozelliklerini kullanmaz
X = np.zeros((len(labels), 1))

# %80 egitim, %20 kalan veri
X_train, X_remaining, y_train, y_remaining = train_test_split(
    X,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# %10 dogrulama, %10 test
X_val, X_test, y_val, y_test = train_test_split(
    X_remaining,
    y_remaining,
    test_size=0.5,
    random_state=42,
    stratify=y_remaining
)

# Referans model
model = DummyClassifier(strategy="most_frequent")

model.fit(X_train, y_train)

# Dogrulama kumesinde tahmin
predictions = model.predict(X_val)

# Performans metrikleri
metrics = {
    "accuracy": float(
        accuracy_score(y_val, predictions)
    ),
    "precision": float(
        precision_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        )
    ),
    "recall": float(
        recall_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        )
    ),
    "f1_score": float(
        f1_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        )
    )
}

print("\nDUMMY CLASSIFIER SONUCLARI\n")

for name, value in metrics.items():
    print(f"{name}: %{value * 100:.2f}")

print("\nSiniflandirma raporu:\n")

print(classification_report(
    y_val,
    predictions,
    labels=list(range(10)),
    zero_division=0
))

# Sonuclari kaydet
with open(
    "results/dummy_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=4)

# Karisiklik matrisi
ConfusionMatrixDisplay.from_predictions(
    y_val,
    predictions,
    labels=list(range(10)),
    cmap="Blues",
    values_format="d"
)

plt.title("DummyClassifier - Karisiklik Matrisi")
plt.xlabel("Tahmin edilen sinif")
plt.ylabel("Gercek sinif")
plt.tight_layout()

plt.savefig(
    "results/dummy_confusion_matrix.png",
    dpi=300
)

print("\nDummyClassifier tamamlandi.")
plt.show()

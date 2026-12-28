
import h5py
import numpy as np
import json
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

Path("results").mkdir(exist_ok=True)

with h5py.File("data/datasets/Galaxy10.h5", "r") as f:
    labels = f["ans"][:]

indices = np.arange(len(labels))

# CNN modelleriyle ayni veri ayrimi
train_idx, remaining_idx, y_train, y_remaining = (
    train_test_split(
        indices,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )
)

val_idx, test_idx, y_val, y_test = train_test_split(
    remaining_idx,
    y_remaining,
    test_size=0.5,
    random_state=42,
    stratify=y_remaining
)

X_train = np.zeros((len(y_train), 1))
X_test = np.zeros((len(y_test), 1))

model = DummyClassifier(strategy="most_frequent")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

report = classification_report(
    y_test,
    predictions,
    labels=list(range(10)),
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=list(range(10))
)

metrics = {
    "model": "DummyClassifier",
    "accuracy": float(
        accuracy_score(y_test, predictions)
    ),
    "precision": report["macro avg"]["precision"],
    "recall": report["macro avg"]["recall"],
    "f1_score": report["macro avg"]["f1-score"],
    "confusion_matrix": matrix.tolist(),
    "classification_report": report
}

with open(
    "results/dummy_metrics_final.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=4)

print("Test goruntu sayisi:", len(y_test))

print("Test sinif dagilimi:")
print(np.bincount(y_test, minlength=10))

for key in ["accuracy", "precision", "recall", "f1_score"]:
    print(f"{key}: %{metrics[key] * 100:.2f}")

fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=list(range(10))
).plot(ax=ax, cmap="Blues", values_format="d")

plt.title("DummyClassifier - Bagimsiz Test")
plt.xlabel("Tahmin edilen sinif")
plt.ylabel("Gercek sinif")
plt.tight_layout()

plt.savefig(
    "results/dummy_confusion_matrix_final.png",
    dpi=300,
    bbox_inches="tight"
)

print("Sonuclar kaydedildi.")

plt.show()

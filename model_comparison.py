
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

Path("results").mkdir(exist_ok=True)

with open("results/dummy_metrics_final.json", "r") as f:
    dummy = json.load(f)

with open("results/cnn_v1_metrics.json", "r") as f:
    v1 = json.load(f)

with open("results/metrics_v2.json", "r") as f:
    v2 = json.load(f)

models = [dummy, v1, v2]
names = ["DummyClassifier", "CNN V1", "CNN V2"]
colors = ["gray", "royalblue", "seagreen"]

keys = ["accuracy", "precision", "recall", "f1_score"]
labels = ["Accuracy", "Precision", "Recall", "Macro F1"]

x = np.arange(len(keys))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 7))

for i, model in enumerate(models):
    values = [model[key] * 100 for key in keys]

    bars = ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=names[i],
        color=colors[i]
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3,
        fontsize=10
    )

ax.set_title(
    "Galaxy10 - Model Performans Karsilastirmasi",
    fontsize=16
)

ax.set_ylabel("Basari (%)")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 100)
ax.legend()
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

plt.tight_layout()

plt.savefig(
    "results/model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

print("Model karsilastirma grafigi kaydedildi.")

plt.show()


import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

Path("results").mkdir(exist_ok=True)

class_names = [
    "Disk - Sarmal kol yok",
    "Tam yuvarlak",
    "Orta yuvarlak",
    "Puro bicimli",
    "Yandan disk - Yuvarlak",
    "Yandan disk - Kutu",
    "Yandan disk - Siskinlik yok",
    "Siki sarmal",
    "Orta sarmal",
    "Gevsek sarmal"
]

with h5py.File("data/datasets/Galaxy10.h5", "r") as f:
    images = f["images"][:]
    labels = f["ans"][:]

classes, counts = np.unique(labels, return_counts=True)

print("Toplam goruntu:", len(images))
print("Goruntu boyutlari:", images.shape)
print("Sinif sayisi:", len(classes))

print("\nSINIF DAGILIMI")

for c, count in zip(classes, counts):
    print(f"Sinif {c}: {count} goruntu "
          f"(%{count / len(labels) * 100:.2f})")

print("\nDengesizlik orani:",
      round(counts.max() / counts.min(), 2))

# Sinif dagilimi grafigi

plt.figure(figsize=(12, 6))

bars = plt.bar(
    classes,
    counts,
    color="royalblue"
)

plt.bar_label(bars)
plt.xticks(classes)
plt.xlabel("Galaksi sinifi")
plt.ylabel("Goruntu sayisi")
plt.title("Galaxy10 - Sinif Dagilimi")
plt.tight_layout()

plt.savefig(
    "results/class_distribution.png",
    dpi=300
)

plt.show()

# Her siniftan ornek goruntu

fig, axes = plt.subplots(2, 5, figsize=(16, 7))

for c, ax in enumerate(axes.flat):
    index = np.where(labels == c)[0][0]

    ax.imshow(images[index])
    ax.set_title(f"{c}: {class_names[c]}", fontsize=9)
    ax.axis("off")

plt.suptitle("Galaxy10 - Ornek Galaksi Goruntuleri")
plt.tight_layout()

plt.savefig(
    "results/galaxy_samples.png",
    dpi=300
)

plt.show()

print("\nEDA tamamlandi.")
print("Grafikler results klasorune kaydedildi.")

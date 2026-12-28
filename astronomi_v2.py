
import h5py
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import json
import random

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from src.GalaxyCNN_v2 import GalaxyCNNv2

# Tekrarlanabilirlik
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

Path("results").mkdir(exist_ok=True)

# Cihaz secimi
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Kullanilan cihaz:", device)

# Veri setini yukle
with h5py.File("data/datasets/Galaxy10.h5", "r") as f:
    images = f["images"][:]
    labels = f["ans"][:]

# Veri setini bol
x_train, x_remaining, y_train, y_remaining = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

x_val, x_test, y_val, y_test = train_test_split(
    x_remaining,
    y_remaining,
    test_size=0.5,
    random_state=42,
    stratify=y_remaining
)

# Veri artirma
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(180)
])


class GalaxyDatasetV2(Dataset):

    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = self.images[index].astype(np.float32)
        image = image / 255.0

        image = torch.from_numpy(image)
        image = image.permute(2, 0, 1)

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return image, label


train_dataset = GalaxyDatasetV2(
    x_train, y_train, train_transform
)

val_dataset = GalaxyDatasetV2(
    x_val, y_val
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

# Sinif agirliklari
counts = np.bincount(y_train, minlength=10)

weights = 1.0 / np.sqrt(counts)
weights = weights / weights.mean()

class_weights = torch.tensor(
    weights,
    dtype=torch.float32
).to(device)

print("Sinif agirliklari:", weights)

# Model
model = GalaxyCNNv2().to(device)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

epochs = 30
patience = 7

best_f1 = -1.0
wait = 0

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": [],
    "val_f1": []
}

# Egitim
for epoch in range(epochs):

    model.train()

    train_loss = 0.0
    train_weight = 0.0
    train_correct = 0
    train_total = 0

    for batch_images, batch_labels in train_loader:

        batch_images = batch_images.to(device)
        batch_labels = batch_labels.to(device)

        optimizer.zero_grad()

        outputs = model(batch_images)
        loss = criterion(outputs, batch_labels)

        loss.backward()
        optimizer.step()

        batch_weight = class_weights[batch_labels].sum().item()

        train_loss += loss.item() * batch_weight
        train_weight += batch_weight

        train_correct += (
            outputs.argmax(dim=1) == batch_labels
        ).sum().item()

        train_total += batch_labels.size(0)

    # Dogrulama
    model.eval()

    val_loss = 0.0
    val_weight = 0.0
    val_correct = 0
    val_total = 0

    true_labels = []
    predicted_labels = []

    with torch.no_grad():

        for batch_images, batch_labels in val_loader:

            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)

            outputs = model(batch_images)
            loss = criterion(outputs, batch_labels)

            predictions = outputs.argmax(dim=1)

            batch_weight = class_weights[batch_labels].sum().item()

            val_loss += loss.item() * batch_weight
            val_weight += batch_weight

            val_correct += (
                predictions == batch_labels
            ).sum().item()

            val_total += batch_labels.size(0)

            true_labels.extend(
                batch_labels.cpu().tolist()
            )

            predicted_labels.extend(
                predictions.cpu().tolist()
            )

    train_loss /= train_weight
    val_loss /= val_weight

    train_accuracy = train_correct / train_total
    val_accuracy = val_correct / val_total

    val_f1 = f1_score(
        true_labels,
        predicted_labels,
        labels=list(range(10)),
        average="macro",
        zero_division=0
    )

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_accuracy"].append(train_accuracy)
    history["val_accuracy"].append(val_accuracy)
    history["val_f1"].append(val_f1)

    scheduler.step(val_f1)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Train Acc: %{train_accuracy * 100:.2f} | "
        f"Val Acc: %{val_accuracy * 100:.2f} | "
        f"Macro F1: %{val_f1 * 100:.2f}"
    )

    # En iyi modeli kaydet
    if val_f1 > best_f1:

        best_f1 = val_f1
        wait = 0

        torch.save(
            model.state_dict(),
            "best_galaxy_model_v2.pth"
        )

        print("En iyi V2 modeli kaydedildi.")

    else:

        wait += 1

        if wait >= patience:

            print("Early Stopping uygulandi.")
            break

# Egitim gecmisini kaydet
with open(
    "results/training_history_v2.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(history, f, indent=4)

# Grafikler
epoch_range = range(
    1, len(history["train_loss"]) + 1
)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(
    epoch_range, history["train_loss"],
    label="Train Loss"
)

axes[0].plot(
    epoch_range, history["val_loss"],
    label="Validation Loss"
)

axes[0].set_title("Loss")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    epoch_range, history["train_accuracy"],
    label="Train Accuracy"
)

axes[1].plot(
    epoch_range, history["val_accuracy"],
    label="Validation Accuracy"
)

axes[1].set_title("Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].legend()
axes[1].grid(alpha=0.3)

axes[2].plot(
    epoch_range, history["val_f1"],
    label="Macro F1",
    color="green"
)

axes[2].set_title("Validation Macro F1")
axes[2].set_xlabel("Epoch")
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/training_curves_v2.png",
    dpi=300
)

print("\nEgitim tamamlandi.")
print(f"En iyi Macro F1: %{best_f1 * 100:.2f}")

plt.savefig("training_curves_v2.png", dpi=300, bbox_inches="tight")
plt.show()
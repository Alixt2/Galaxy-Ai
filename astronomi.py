import h5py
import matplotlib.pyplot as plt
import torch
import numpy as np
import sklearn
from src import GalaxyDataSet
from src import GalaxyCNN as GC
from sklearn.model_selection import train_test_split


path = "data/datasets/Galaxy10.h5"

with h5py.File(path, "r") as fo:
    images = fo["images"][:]
    labels = fo["ans"][:]
    x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(images, labels, test_size = 0.2 , random_state = 42, stratify = labels)
    x_val, x_test, y_val, y_test = sklearn.model_selection.train_test_split(
    x_test,
    y_test,
    test_size=0.5,
    random_state=42,
    stratify=y_test
)

    train_dataset = GalaxyDataSet.GalaxyDataset(x_train, y_train)
    val_dataset = GalaxyDataSet.GalaxyDataset(x_val, y_val)
    test_dataset = GalaxyDataSet.GalaxyDataset(x_test, y_test)
    train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)
    train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = torch.utils.data.DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = GC.GalaxyCNN().to(device)

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 10

best_val_loss = float("inf")

for epoch in range(epochs):
    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0


    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        train_loss += loss.item() * batch_size
        train_correct += (outputs.argmax(dim=1) == labels).sum().item()
        train_total += batch_size

    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            val_loss += loss.item() * batch_size
            val_correct += (outputs.argmax(dim=1) == labels).sum().item()
            val_total += batch_size

    print(
        f"Tekrar {epoch + 1}/{epochs} | "
        f"Eğitim Kaybı: {train_loss / train_total:.4f} | "
        f"Eğitim Doğruluğu: {train_correct / train_total:.2%} | "
        f"Veri Kaybı: {val_loss / val_total:.4f} | "
        f"Veri Doğruluğu: {val_correct / val_total:.2%}"
    )
    average_val_loss = val_loss / val_total
    if average_val_loss < best_val_loss:
        best_val_loss = average_val_loss
        torch.save(model.state_dict(), "best_galaxy_model.pth")
        print("En iyi model kaydedildi.")
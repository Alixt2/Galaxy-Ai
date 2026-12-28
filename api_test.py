import h5py
from PIL import Image

with h5py.File("data/datasets/Galaxy10.h5", "r") as f:
    image = f["images"][0]
    label = f["ans"][0]

    Image.fromarray(image).save("test_galaxy.png")

    print("Gerçek sınıf:", label)
    print("Goruntu kaydedildi.") 
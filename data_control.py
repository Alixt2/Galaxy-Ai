import h5py
import numpy as np

with h5py.File("data/datasets/Galaxy10.h5", "r") as f:
    print("Görüntü boyutları:", f["images"].shape)
    print("Sınıflar: ", np.unique(f["ans"][:]))
    print("Veri tipi: ", f["images"].dtype)
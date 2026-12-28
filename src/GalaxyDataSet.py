import torch
import numpy as np

from torch.utils.data import Dataset


class GalaxyDataset(Dataset):

    def __init__(self, images, labels):

        self.images = images
        self.labels = labels

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        image = self.images[index]
        label = self.labels[index]

        image = image.astype(np.float32)
        image = image / 255.0

        image = torch.from_numpy(image)
        image = image.permute(2, 0, 1)

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return image, label
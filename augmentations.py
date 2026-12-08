"""Data augmentation tools for task c).

Contains the Cutout augmentation and the EarlyStopping helper used in
main.py. When run directly, it plots a few training images together with
randomly augmented versions (Figure in the report).
"""

import torch
import numpy as np
from load_data import load_pet_dataset
import matplotlib.pyplot as plt
import torchvision.transforms as transforms

class Cutout:
    """Sets a random square to 0 in a tensor image (C x H x W)."""
    def __init__(self, size=56):
        self.size = size

    def __call__(self, img):
        _, h, w = img.shape
        cy = np.random.randint(h)
        cx = np.random.randint(w)
        y1, y2 = max(0, cy - self.size // 2), min(h, cy + self.size // 2)
        x1, x2 = max(0, cx - self.size // 2), min(w, cx + self.size // 2)
        img = img.clone()
        img[:, y1:y2, x1:x2] = 0
        return img


class EarlyStopping:
    """Stops training when the validation loss stops improving."""
    def __init__(self, patience, delta, path="checkpoint.pth"):
        self.patience = patience
        self.delta = delta
        self.path = path
        self.best_loss = np.inf
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss, model):
        if val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter = 0
            torch.save(model.state_dict(), self.path)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


# ---- Visualizing the augmentations (task c III) ----
# Same pipeline as in main.py, repeated here so the script can run on its own.
mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

augment = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
    Cutout(size=56),
])

def denormalize(img):
    # undo Normalize so the image can be displayed
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (img * s + m).clamp(0, 1).permute(1, 2, 0).numpy()

if __name__ == "__main__":
    train_ds, _ = load_pet_dataset()
    label_feature = train_ds.features["label"]

    indices = [0, 400, 1200, 2000]   # change to show other breeds
    n_aug = 4

    # One row per image: original in the first column, augmented versions after
    fig, axes = plt.subplots(len(indices), n_aug + 1, figsize=(3 * (n_aug + 1), 3 * len(indices)))
    for row, idx in enumerate(indices):
        ex = train_ds[idx]
        original = ex["image"].convert("RGB")

        axes[row, 0].imshow(original)
        axes[row, 0].set_title(f"Original\n{label_feature.int2str(ex['label'])}", fontsize=9)
        axes[row, 0].axis("off")

        for col in range(1, n_aug + 1):
            axes[row, col].imshow(denormalize(augment(original)))
            axes[row, col].set_title(f"Augmented {col}", fontsize=9)
            axes[row, col].axis("off")

    plt.tight_layout()
    plt.savefig("augmentation_examples.png", dpi=200)
    plt.show()
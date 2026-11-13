import torch
import numpy as np


class Cutout:
    """Setter en tilfeldig firkant til 0 i bildet (tensor C x H x W)."""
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
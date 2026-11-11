##  install Hugging Face’s datasets library.

import random
import matplotlib.pyplot as plt
from datasets import load_dataset

def load_pet_dataset():
    train_ds = load_dataset("timm/oxford-iiit-pet", split="train")
    test_ds = load_dataset("timm/oxford-iiit-pet", split="test")

    return train_ds, test_ds

if __name__ == "__main__":
    ds = load_dataset("timm/oxford-iiit-pet", split="train")
    label_feature = ds.features["label"]

    print(ds)
    ## the number of classes in the dataset
    print("Number of classes:", label_feature.num_classes)
    ## randmly sample 8 images
    indices = random.sample(range(len(ds)), 8)
    ## 2 rows and 4 columns
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, i in zip(axes.flat, indices):
        ex = ds[i]
        ax.imshow(ex["image"])
        ax.set_title(label_feature.int2str(ex["label"]), fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
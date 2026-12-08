import random
import matplotlib.pyplot as plt
from datasets import load_dataset
import os
import pandas as pd

"""Loading of the Oxford-IIIT Pet dataset and saving of training results.

The dataset is downloaded from Hugging Face"""

def load_pet_dataset():
    train_ds = load_dataset("timm/oxford-iiit-pet", split="train")
    test_ds = load_dataset("timm/oxford-iiit-pet", split="test")

    return train_ds, test_ds

os.makedirs("results", exist_ok=True)

# After forgetting to plot Loss, I chose to save all future data from resnet and mobilenet
def save_training_results(name, train_losses, val_losses,
                          train_accuracies, val_accuracies,
                          test_accuracy):

#Saves per-epoch loss and accuracy to results/<name>_results.csv and the test accuracy to results/<name>_test_accuracy.txt.
    results = pd.DataFrame({
        "epoch": range(1, len(train_losses) + 1),
        "train_loss": train_losses,
        "val_loss": val_losses,
        "train_accuracy": train_accuracies,
        "val_accuracy": val_accuracies
    })

    results.to_csv(
        f"results/{name}_results.csv",
        index=False
    )

    with open(f"results/{name}_test_accuracy.txt", "w") as f:
        f.write(f"Test Accuracy: {test_accuracy:.2f}%")


if __name__ == "__main__":
    ds = load_dataset("timm/oxford-iiit-pet", split="train")
    label_feature = ds.features["label"]

    print(ds)
    ## the number of classes in the dataset
    print("Number of classes:", label_feature.num_classes)

    # Show 8 random training images with their breed names
    indices = random.sample(range(len(ds)), 8)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, i in zip(axes.flat, indices):
        ex = ds[i]
        ax.imshow(ex["image"])
        ax.set_title(label_feature.int2str(ex["label"]), fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
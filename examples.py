"""Plots example test images that were classified correctly and incorrectly.

Loads the saved MobileNetV3-Large weights from task c), runs the test set
once and saves a figure with 4 correct and 4 incorrect predictions.
No training is needed. Run main.py first to create the .pth file.
"""

import random
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision.models import mobilenet_v3_large, AlexNet_Weights
from load_data import load_pet_dataset

MODEL_PATH = "best_mobilenetv3_default_c.pth"
NUM_CLASSES = 37
random.seed(0) # same examples every time the script is run

_, test_ds = load_pet_dataset()
names = test_ds.features["label"].names # breed names for the plot titles
preprocess = AlexNet_Weights.DEFAULT.transforms()  # same as in main.py

# Rebuild the model with a 37-class output layer and load the trained weights
model = mobilenet_v3_large(weights=None)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# Predict every test image and sort them into correct and wrong
correct, wrong = [], []
with torch.no_grad():
    for i in range(len(test_ds)):
        ex = test_ds[i]
        x = preprocess(ex["image"].convert("RGB")).unsqueeze(0) # add batch dimension
        pred = model(x).argmax(1).item()
        (correct if pred == ex["label"] else wrong).append((i, ex["label"], pred))

# Sanity check: should match the test accuracy reported in the report
print(f"Test accuracy: {100 * len(correct) / len(test_ds):.2f}%")  # should be 88.39%

# Plot 4 random correct (top row, green) and 4 random wrong (bottom row, red)
samples = random.sample(correct, 4) + random.sample(wrong, 4)
fig, axes = plt.subplots(2, 4, figsize=(12, 6.5))
for ax, (i, true, pred) in zip(axes.flat, samples):
    # Show the original image, not the normalized tensor
    ax.imshow(test_ds[i]["image"].convert("RGB").resize((224, 224)))
    color = "green" if true == pred else "red"
    ax.set_title(f"True: {names[true]}\nPred: {names[pred]}", fontsize=9, color=color)
    ax.axis("off")
plt.tight_layout(h_pad=2.5)
plt.savefig("figures/prediction_examples.png", dpi=200, bbox_inches="tight")
plt.show()
# Pet Breed Classification with Deep Learning Networks – Machine Vision (AUT-2802)

Code for the experiments in the report: AlexNet, ResNet18 and MobileNetV3-Large
on the 37-class Oxford-IIIT Pet dataset. This repository covers tasks b) and c).
Hyperparameter tuning with Ray Tune (task d) is in a separate Google Colab notebook.

## Requirements
```
pip install torch torchvision datasets pandas matplotlib numpy
```
The dataset (`timm/oxford-iiit-pet`) is downloaded automatically from Hugging Face on the first run.

## Files
| File | Description |
|---|---|
| `main.py` | Runs the experiments for task b) and c) |
| `augmentations.py` | Cutout, EarlyStopping and the augmentation visualization |
| `load_data.py` | Loads the dataset and saves training results to CSV |
| `visualization.py` | Plots loss and accuracy curves |
| `examples.py` | Plots correct and incorrect test predictions |

## Running the experiments
All experiments are in `main.py`. Each one is wrapped in `''' ... '''` so that
only one runs at a time. Remove the quotes around the block you want to run, then run main.py.

- **Task b)** Six blocks: each model with default and random weights, 10 epochs.
- **Task c)** Three blocks: each model with default weights, data augmentation,
  weight decay (5e-4) and early stopping (patience 5, max 20 epochs).

Each run saves:
- the best weights to `best_<name>.pth` (not included in the repository because of their size)
- loss and accuracy curves to `figures/`
- per-epoch results and test accuracy to `results/`
  (not available for the two AlexNet runs in task b)

## Other scripts
- `python augmentations.py` – saves `figures/augmentation_examples.png`
- `python examples.py` – needs `best_mobilenetv3_default_c.pth` from task c);
  saves `figures/prediction_examples.png`

## Setup
- Train/validation split: stratified 80/20 with seed 27 (2944/736 images), test set: 3669 images
- Batch size 32, learning rate 1e-4, Adam, cross-entropy loss

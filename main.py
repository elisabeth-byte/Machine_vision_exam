from load_data import load_pet_dataset, save_training_results
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.models import alexnet, AlexNet_Weights, resnet18, ResNet18_Weights, mobilenet_v3_large, MobileNet_V3_Large_Weights
from visualization import plot_loss, plot_accuracy
import torchvision.transforms as transforms
from augmentations import Cutout, EarlyStopping

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#Wraps a Hugging Face dataset so it can be used with a PyTorch DataLoader.
class PetDataset(Dataset):
    def __init__(self, hf_ds, transform):
        self.ds = hf_ds
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        ex = self.ds[idx]
        return self.transform(ex["image"].convert("RGB")), ex["label"]


"""Trains and validates a model, then evaluates the best weights on the test set.

   Without early stopping (task b), the checkpoint with the highest validation
   accuracy is saved. With early stopping (task c), the checkpoint with the
   lowest validation loss is saved, and training stops after `patience` epochs
   without improvement.
   """
def run_experiment(model, train_loader, val_loader, test_loader, num_epochs, lr=1e-4,
                   weight_decay=0.0, patience=None, delta=1e-4, name="run"):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    early_stopping = EarlyStopping(patience, delta, path=f"best_{name}.pth") if patience else None

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        # --- train ---
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        train_losses.append(running_loss / len(train_loader))
        train_accs.append(100 * correct / total)

        # --- val ---
        model.eval()
        running_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                running_loss += criterion(outputs, labels).item()
                correct += (outputs.argmax(1) == labels).sum().item()
                total += labels.size(0)
        val_losses.append(running_loss / len(val_loader))
        val_accs.append(100 * correct / total)

        print(f"[{name}] Epoch {epoch+1}/{num_epochs} "
              f"Train Loss: {train_losses[-1]:.4f} Acc: {train_accs[-1]:.2f}% | "
              f"Val Loss: {val_losses[-1]:.4f} Acc: {val_accs[-1]:.2f}%")


        if early_stopping:
            # saves best weights (lowest val loss) and stops after `patience` epochs without improvement
            early_stopping(val_losses[-1], model)
            if early_stopping.early_stop:
                print(f"[{name}] Early stopping after epoch {epoch + 1}")
                break
        elif val_accs[-1] > best_val_acc:
            best_val_acc = val_accs[-1]
            torch.save(model.state_dict(), f"best_{name}.pth")

    # --- test with the best weights ---
    model.load_state_dict(torch.load(f"best_{name}.pth"))
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            correct += (model(inputs).argmax(1) == labels).sum().item()
            total += labels.size(0)
    test_acc = 100 * correct / total
    print(f"[{name}] Test Accuracy: {test_acc:.2f}%")

    return {"name": name, "train_losses": train_losses, "val_losses": val_losses,
            "train_accs": train_accs, "val_accs": val_accs, "test_acc": test_acc}



if __name__ == "__main__":
    # ---- Data ----
    train_ds, test_ds = load_pet_dataset()
    num_classes = train_ds.features["label"].num_classes  # 37

    # Stratified 80/20 train/val split with a fixed seed
    splits = train_ds.train_test_split(test_size=0.2, seed=27, stratify_by_column="label")
    train_ds, val_ds = splits["train"], splits["test"]
    print(f"train/val/test: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    # Standard preprocessing (resize, center crop, ImageNet normalization), no augmentation.
    # Used in task b) and for the test set in task c)
    weights = AlexNet_Weights.DEFAULT
    preprocess = weights.transforms()

    train_loader = DataLoader(PetDataset(train_ds, preprocess), batch_size=32, shuffle=True, num_workers=2)
    val_loader   = DataLoader(PetDataset(val_ds, preprocess),   batch_size=32, shuffle=False, num_workers=2)
    test_loader  = DataLoader(PetDataset(test_ds, preprocess),  batch_size=32, shuffle=False, num_workers=2)

    # ImageNet mean and std, needed since the augmentation pipeline is built manually
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet

    # Random data augmentation pipeline (task c)
    augment = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        Cutout(size=56),
    ])

    # Random augmentation on both train and validation data
    train_loader_aug = DataLoader(PetDataset(train_ds, augment), batch_size=32, shuffle=True, num_workers=2)
    val_loader_aug   = DataLoader(PetDataset(val_ds, augment),   batch_size=32, shuffle=False, num_workers=2)
    # The test set is left untouched (uses preprocess)

    num_epochs = 10
    results = {}

# Each experiment is wrapped in ''' ... ''' so that only one runs at a time.
# Remove the quotes around the block you want to run.
    #TASK B) DEFAULT VS RANDOM
    '''
    # ---- Model: AlexNet with default weights ----
    model = alexnet(weights=weights)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

    results["alexnet_default"] = run_experiment(
        model, train_loader, val_loader, test_loader, num_epochs=num_epochs, name="alexnet_default"
    )
    res = results["alexnet_default"]
    plot_loss(res["train_losses"], res["val_losses"], num_epochs, res["name"])
    plot_accuracy(res["train_accs"], res["val_accs"], num_epochs, res["name"])
    '''
    '''
    # ---- Modell: AlexNet med random weights ----
    model = alexnet(weights=None)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

    results["alexnet_random"] = run_experiment(
        model, train_loader, val_loader, test_loader, num_epochs=num_epochs, name="alexnet_random"
    )
    res = results["alexnet_random"]
    plot_loss(res["train_losses"], res["val_losses"], num_epochs, res["name"])
    plot_accuracy(res["train_accs"], res["val_accs"], num_epochs, res["name"])
    '''
    '''
    # ---- Modell: ResNet18 med default weights ----
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    results["resnet18_default"] = run_experiment(
        model, train_loader, val_loader, test_loader, num_epochs=num_epochs, name="resnet18_default"
    )
    res = results["resnet18_default"]
    save_training_results(
        res["name"],
        res["train_losses"],
        res["val_losses"],
        res["train_accs"],
        res["val_accs"],
        res["test_acc"]
    )
    plot_loss(res["train_losses"], res["val_losses"], num_epochs, res["name"])
    plot_accuracy(res["train_accs"], res["val_accs"], num_epochs, res["name"])

    '''
    '''
    # ---- Modell: ResNet18 med random weights ----
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    results["resnet18_random"] = run_experiment(
        model, train_loader, val_loader, test_loader, num_epochs=num_epochs, name="resnet18_random"
    )
    res = results["resnet18_random"]
    save_training_results(
        res["name"],
        res["train_losses"],
        res["val_losses"],
        res["train_accs"],
        res["val_accs"],
        res["test_acc"]
    )
    plot_loss(res["train_losses"], res["val_losses"], num_epochs, res["name"])
    plot_accuracy(res["train_accs"], res["val_accs"], num_epochs, res["name"])
    '''

    '''
    # ---- Modell: MobileNetV3-Large med default weights ----
    model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    results["mobilenetv3_default"] = run_experiment(
        model, train_loader, val_loader, test_loader, num_epochs=num_epochs, name="mobilenetv3_default"
    )
    res = results["mobilenetv3_default"]
    save_training_results(
        res["name"],
        res["train_losses"],
        res["val_losses"],
        res["train_accs"],
        res["val_accs"],
        res["test_acc"]
    )
    plot_loss(res["train_losses"], res["val_losses"], num_epochs, res["name"])
    plot_accuracy(res["train_accs"], res["val_accs"], num_epochs, res["name"])

    '''
    '''
    # ---- Modell: MobileNetV3-Large med random weights ----
    model = mobilenet_v3_large(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    results["mobilenetv3_random"] = run_experiment(
        model, train_loader, val_loader, test_loader, num_epochs=num_epochs, name="mobilenetv3_random"
    )
    res = results["mobilenetv3_random"]
    save_training_results(
        res["name"],
        res["train_losses"],
        res["val_losses"],
        res["train_accs"],
        res["val_accs"],
        res["test_acc"]
    )
    plot_loss(res["train_losses"], res["val_losses"], num_epochs, res["name"])
    plot_accuracy(res["train_accs"], res["val_accs"], num_epochs, res["name"])
    '''

    # TASK C) STABLE TRAINING TECHNIQUES
    num_epochs = 20
    patience = 5

    # ----------default + augmentation + weight decay + early stopping
    # ---- AlexNet  ----
    '''
    model = alexnet(weights=weights)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

    results["alexnet_default_c"] = run_experiment(
        model, train_loader_aug, val_loader_aug, test_loader, num_epochs=num_epochs,
        weight_decay=5e-4, patience=patience, name="alexnet_default_c"
    )
    res = results["alexnet_default_c"]
    save_training_results(res["name"], res["train_losses"], res["val_losses"],
                          res["train_accs"], res["val_accs"], res["test_acc"])
    n = len(res["train_losses"])
    plot_loss(res["train_losses"], res["val_losses"], n, res["name"])
    plot_accuracy(res["train_accs"], res["val_accs"], n, res["name"])
    '''
    # ---- ResNet18 ----
    '''
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    results["resnet18_default_c"] = run_experiment(
        model, train_loader_aug, val_loader_aug, test_loader, num_epochs=num_epochs,
        weight_decay=5e-4, patience=patience, name="resnet18_default_c"
    )
    res = results["resnet18_default_c"]
    save_training_results(res["name"], res["train_losses"], res["val_losses"],
                          res["train_accs"], res["val_accs"], res["test_acc"])
    n = len(res["train_losses"])
    plot_loss(res["train_losses"], res["val_losses"], n, res["name"])
    plot_accuracy(res["train_accs"], res["val_accs"], n, res["name"])
    '''
    # ---- MobileNetV3-Large ----


    model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    results["mobilenetv3_default_c"] = run_experiment(
        model, train_loader_aug, val_loader_aug, test_loader, num_epochs=num_epochs,
        weight_decay=5e-4, patience=patience, name="mobilenetv3_default_c"
    )
    res = results["mobilenetv3_default_c"]
    save_training_results(res["name"], res["train_losses"], res["val_losses"],
                          res["train_accs"], res["val_accs"], res["test_acc"])
    n = len(res["train_losses"])
    plot_loss(res["train_losses"], res["val_losses"], n, res["name"])
    plot_accuracy(res["train_accs"], res["val_accs"], n, res["name"])
    

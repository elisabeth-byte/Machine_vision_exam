from load_data import load_pet_dataset, save_training_results
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.models import alexnet, AlexNet_Weights, resnet18, ResNet18_Weights
from visualization import plot_loss, plot_accuracy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PetDataset(Dataset):
    def __init__(self, hf_ds, transform):
        self.ds = hf_ds
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        ex = self.ds[idx]
        return self.transform(ex["image"].convert("RGB")), ex["label"]


def run_experiment(model, train_loader, val_loader, test_loader, num_epochs, lr=1e-4, name="run"):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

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

        if val_accs[-1] > best_val_acc:
            best_val_acc = val_accs[-1]
            torch.save(model.state_dict(), f"best_{name}.pth")

    # --- test med beste vekter ---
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

    # 80/20 train/val, stratifisert og med fast seed
    splits = train_ds.train_test_split(test_size=0.2, seed=27, stratify_by_column="label")
    train_ds, val_ds = splits["train"], splits["test"]
    print(f"train/val/test: {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    # Samme transform på alt
    weights = AlexNet_Weights.DEFAULT
    preprocess = weights.transforms()

    train_loader = DataLoader(PetDataset(train_ds, preprocess), batch_size=32, shuffle=True, num_workers=2)
    val_loader   = DataLoader(PetDataset(val_ds, preprocess),   batch_size=32, shuffle=False, num_workers=2)
    test_loader  = DataLoader(PetDataset(test_ds, preprocess),  batch_size=32, shuffle=False, num_workers=2)

    num_epochs = 10
    results = {}

    '''
    # ---- Modell: AlexNet med default weights ----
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

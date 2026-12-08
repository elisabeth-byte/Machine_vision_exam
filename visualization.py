import matplotlib.pyplot as plt

#Plotting functions for training and validation curves.

def plot_loss(train_losses, val_losses, num_epochs, name):
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, num_epochs + 1), train_losses, label='Training Loss')
    plt.plot(range(1, num_epochs + 1), val_losses, label='Validation Loss')
    plt.grid()
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title(f'Training and Validation Loss ({name})')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"figures/{name}_loss.png", dpi=200)
    plt.close()


def plot_accuracy(train_accuracies, val_accuracies, num_epochs, name):
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, num_epochs + 1), train_accuracies, label='Training Accuracy')
    plt.plot(range(1, num_epochs + 1), val_accuracies, label='Validation Accuracy')
    plt.grid()
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.title(f'Training and Validation Accuracy ({name})')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"figures/{name}_acc.png", dpi=200)
    plt.close()



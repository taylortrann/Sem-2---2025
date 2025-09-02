import torch
from tqdm import tqdm
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
from torchmetrics.functional import accuracy, precision, recall, f1_score
from torchvision.transforms import ToTensor, Resize
from torch.utils.data import random_split
import torch.nn as nn
from timeit import default_timer as timer
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchmetrics.functional import accuracy, precision, recall, f1_score, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay

device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')

LABELS = ['Bulbasaur', 'Meowth', 'Mew', 'Pidgeot', 'Pikachu', 'Snorlax', 'Squirtle', 'Venusaur', 'Wartortle', 'Zubat']
NUM_CLASSES = len(LABELS)

class PokemonClassificationModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # Conv blocks with BN
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2   = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3   = nn.BatchNorm2d(128)

        # Downsample
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # Global Average Pooling head (robust to spatial size)
        self.gap  = nn.AdaptiveAvgPool2d((1,1))
        self.dropout = nn.Dropout(0.7)
        self.fc   = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 256->128
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 128->64
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # 64->32
        x = self.gap(x)                                 # -> (B,128,1,1)
        x = torch.flatten(x, 1)                         # -> (B,128)
        x = self.dropout(x)
        x = self.fc(x)
        return x
        


def train_model():
    """
    Train the model over a single epoch
    :return: training loss and training accuracy
    """
    train_loss = 0.0
    train_acc = 0.0
    model.train()

    for (img, label) in tqdm(train_loader, ncols=80, desc='Training'):
        # Get a batch
        img, label = img.to(device, dtype=torch.float), label.to(device, dtype=torch.long)

        # Set the gradients to zero before starting backpropagation
        optimizer.zero_grad()

        # Perform a feed-forward pass
        logits = model(img)

        # Compute the batch loss
        loss = loss_fn(logits, label)

        # Compute gradient of the loss fn w.r.t the trainable weights
        loss.backward()

        # Update the trainable weights
        optimizer.step()

        # Accumulate the batch loss
        train_loss += loss.item()

        # Get the predictions to calculate the accuracy for every iteration. Remember to accumulate the accuracy
        prediction = logits.argmax(axis=1)
        train_acc += accuracy(prediction, label, task='multiclass', average='macro', num_classes=NUM_CLASSES).item()

    return train_loss / len(train_loader), train_acc / len(train_loader)


def validate_model():
    """
    Validate the model over a single epoch
    :return: validation loss and validation accuracy
    """
    model.eval()
    valid_loss = 0.0
    val_acc = 0.0

    with torch.no_grad():
        for (img, label) in tqdm(val_loader, ncols=80, desc='Valid'):
            # Get a batch
            img, label = img.to(device, dtype=torch.float), label.to(device, dtype=torch.long)

            # Perform a feed-forward pass
            logits = model(img)

            # Compute the batch loss
            loss = loss_fn(logits, label)

            # Accumulate the batch loss
            valid_loss += loss.item()

            # Get the predictions to calculate the accuracy for every iteration. Remember to accumulate the accuracy
            prediction = logits.argmax(axis=1)
            val_acc += accuracy(prediction, label, task='multiclass', average='macro', num_classes=NUM_CLASSES).item()

    return valid_loss / len(val_loader), val_acc / len(val_loader)


def test_model():
    """
    Test the trained model
    :return: classification metrics on the test set
    """
    model.eval()
    all_preds, all_labels = [], []
  
    for (img, label) in tqdm(test_loader, ncols=80, desc='Test'):

        # Get a batch
        img, label = img.to(device), label.to(device)

        # Perform a feed-forward pass
        logits = model(img)

        # Get the predictions
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(label.cpu().tolist())


    preds_t = torch.tensor(all_preds)
    labels_t = torch.tensor(all_labels)

    # Compute the classification metrics
    acc = accuracy(preds_t, labels_t, task='multiclass', average='macro', num_classes=NUM_CLASSES).item()
    prec = precision(preds_t, labels_t, task='multiclass', average='macro', num_classes=NUM_CLASSES).item()
    rec = recall(preds_t, labels_t, task='multiclass', average='macro', num_classes=NUM_CLASSES).item()
    f1 = f1_score(preds_t, labels_t, task='multiclass', average='macro', num_classes=NUM_CLASSES).item()
    return acc, prec, rec, f1, all_labels, all_preds

if __name__ == "__main__":

    # STEP 1. Load the dataset
    transform = transforms.Compose([Resize((256, 256)), ToTensor()])
    data = ImageFolder(root='PokemonData', transform=transform)
    train_set, test_set, val_set = random_split(data, [0.6, 0.2, 0.2])

    # STEP 2. Create data loaders
    train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=16, shuffle=False)

    # STEP 3. Create a CNN model
    model = PokemonClassificationModel()
    model.to(device)
    

    # STEP 4. Specify loss function and optimizer
    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=3e-4, weight_decay=1e-4) # Decaying learning rate and weight decay



    # STEP 5. Train the model with 100 epochs
    best_val_acc = 0
    best_epoch = 0
    
    # Lists to track training progress
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    for epoch in range(100):

        # STEP 5.1. Train the model over a single epoch
        train_loss, train_acc = train_model()

        # STEP 5.2. Validate the model after training
        val_loss, val_acc = validate_model()

        # Store metrics for plotting
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        # STEP 5.3. Save the model if the validation accuracy is increasing
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), 'best_model.pth')
            print(f"New best model at epoch {epoch+1} with validation accuracy: {val_acc:.4f}")
        print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} acc={train_acc:.4f} | val_loss={val_loss:.4f} acc={val_acc:.4f}")
    
    model.load_state_dict(torch.load('best_model.pth', map_location=device))
    print(f'\nBest model loaded from epoch {best_epoch+1} with validation accuracy: {best_val_acc:.4f}')

    # Plot training and validation curves
    plt.figure(figsize=(12, 5))
    
    # Plot 1: Training and Validation Loss
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss', color='blue')
    plt.plot(val_losses, label='Validation Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot 2: Training and Validation Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Training Accuracy', color='blue')
    plt.plot(val_accuracies, label='Validation Accuracy', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # Print analysis of the training curves
    print("\n=== TRAINING CURVE ANALYSIS ===")
    print(f"Final Training Loss: {train_losses[-1]:.4f}")
    print(f"Final Validation Loss: {val_losses[-1]:.4f}")
    print(f"Final Training Accuracy: {train_accuracies[-1]:.4f}")
    print(f"Final Validation Accuracy: {val_accuracies[-1]:.4f}")
    

    # STEP 6. Evaluate the CNN on the test dataset
    test_acc, test_prec, test_rec, test_f1, y_true, y_pred = test_model()
    print(f'Accuracy : {test_acc:.4f}')
    print(f'Precision: {test_prec:.4f}')
    print(f'Recall   : {test_rec:.4f}')
    print(f'F1-score : {test_f1:.4f}')
    
    # STEP 7. Plot the confusion matrix
    from sklearn.metrics import confusion_matrix as sk_confusion_matrix
    cm = sk_confusion_matrix(y_true, y_pred)
    cm_display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS)
    cm_display.plot(cmap='Blues', values_format='d')
    plt.title(f'Confusion Matrix - Test Accuracy: {test_acc:.4f}')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

    

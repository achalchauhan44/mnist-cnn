import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import numpy as np


# ---- Device setup ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ---- Transform pipeline ----
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# ---- Datasets ----
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

print(f"Train dataset size: {len(train_dataset)}")
print(f"Test dataset size: {len(test_dataset)}")

# ---- Inspect one sample ----
image, label = train_dataset[0]
print(f"Image tensor shape: {image.shape}")
print(f"Image dtype: {image.dtype}")
print(f"Label: {label}")
print(f"Pixel value range: min={image.min().item():.4f}, max={image.max().item():.4f}")

# ---- Visualize a few samples ----
fig, axes = plt.subplots(1, 6, figsize=(12, 2))
for i in range(6):
    img, lbl = train_dataset[i]
    axes[i].imshow(img.squeeze(), cmap='gray')
    axes[i].set_title(f"Label: {lbl}")
    axes[i].axis('off')
plt.tight_layout()
plt.savefig('sample_digits.png')
print("Saved sample_digits.png")

# ---- DataLoaders ----
batch_size = 64

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ---- Inspect one batch ----
images, labels = next(iter(train_loader))
print(f"Batch image shape: {images.shape}")
print(f"Batch label shape: {labels.shape}")
print(f"Number of batches in train_loader: {len(train_loader)}")
print(f"Number of batches in test_loader: {len(test_loader)}")

# ---- CNN Model ----
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = x.view(x.size(0), -1)

        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x

# ---- Sanity check the model ----
model = CNN().to(device)
print(model)

sample_batch, _ = next(iter(train_loader))
sample_batch = sample_batch.to(device)
output = model(sample_batch)
print(f"Output shape: {output.shape}")

# ---- Loss function and optimizer ----
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ---- One-batch loss sanity check ----
sample_images, sample_labels = next(iter(train_loader))
sample_images, sample_labels = sample_images.to(device), sample_labels.to(device)

outputs = model(sample_images)
loss = criterion(outputs, sample_labels)

print(f"Sample loss (before training): {loss.item():.4f}")

# ---- Training loop ----
num_epochs = 5

train_losses = []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        if batch_idx % 200 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx}/{len(train_loader)}], Loss: {loss.item():.4f}")

    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)
    print(f"==> Epoch [{epoch+1}/{num_epochs}] completed. Average Loss: {avg_loss:.4f}")

print("Training finished.")

# ---- Evaluation on test set ----
model.eval()

correct = 0
total = 0
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, dim=1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

test_accuracy = 100 * correct / total
print(f"Test Accuracy: {test_accuracy:.2f}% ({correct}/{total})")

# ---- Sample predictions visualization ----
model.eval()
sample_images, sample_labels = next(iter(test_loader))
sample_images, sample_labels = sample_images.to(device), sample_labels.to(device)

with torch.no_grad():
    outputs = model(sample_images)
    probs = torch.softmax(outputs, dim=1)
    confidences, predictions = torch.max(probs, dim=1)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    img = sample_images[i].cpu().squeeze()
    true_label = sample_labels[i].item()
    pred_label = predictions[i].item()
    conf = confidences[i].item()

    ax.imshow(img, cmap='gray')
    color = 'green' if pred_label == true_label else 'red'
    ax.set_title(f"True: {true_label}, Pred: {pred_label}\nConf: {conf:.2%}", color=color, fontsize=9)
    ax.axis('off')

plt.tight_layout()
plt.savefig('sample_predictions.png')
print("Saved sample_predictions.png")

# ---- Confusion matrix ----
cm = confusion_matrix(all_labels, all_preds)

fig, ax = plt.subplots(figsize=(8, 8))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xlabel('Predicted Label')
ax.set_ylabel('True Label')
ax.set_title('Confusion Matrix')

for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i, j], ha='center', va='center',
                color='white' if cm[i, j] > cm.max() / 2 else 'black')

plt.colorbar(im)
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("Saved confusion_matrix.png")

# ---- Training loss curve ----
plt.figure(figsize=(8, 5))
plt.plot(range(1, num_epochs + 1), train_losses, marker='o')
plt.xlabel('Epoch')
plt.ylabel('Average Training Loss')
plt.title('Training Loss Over Epochs')
plt.grid(True)
plt.savefig('loss_curve.png')
print("Saved loss_curve.png")
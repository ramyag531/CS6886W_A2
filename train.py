import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import torch.nn.init as init
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch
import random
import numpy as np
import torch.optim as optim
import matplotlib.pyplot as plt
import os

from mobilenet import MobileNetV2_CIFAR10
from dataloader import GetCifar10

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)
os.makedirs("data", exist_ok=True)

model = MobileNetV2_CIFAR10()
print(model)

criterion = nn.CrossEntropyLoss()
lr = 0.001
epochs = 100
optimizer = optim.Adam(model.parameters(), lr=lr)

train_losses = []
train_accs = []
test_accs = []

def eval(model,data):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in data:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = outputs.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    acc = 100. * correct / total
    return acc

def train_model(model,epochs,optimizer,train_loader,test_loader):

    best_acc = 0
    for epoch in range(epochs):
      model.train()
      running_loss = 0.0
      for data, target in train_loader:
          data, target = data.to(device), target.to(device)
          optimizer.zero_grad()
          outputs = model(data)
          loss = criterion(outputs, target)
          loss.backward()
          optimizer.step()
          running_loss += loss.item()

      avg_loss = running_loss / len(train_loader)
      train_acc = eval(model,train_loader)
      test_acc = eval(model,test_loader)
      
      #Save the data to use for quantize experiment
      if test_acc > best_acc:
        best_acc = test_acc
        torch.save(model.state_dict(), "data/baseline_fp32.pt")
      train_losses.append(avg_loss)
      train_accs.append(train_acc)
      test_accs.append(test_acc)
      print(f"Epoch {epoch} - Train_Loss: {running_loss/len(train_loader):.4f} , Train_acc: {train_acc}, Test_acc : {test_acc}")

model = model.to(device)

train_loader, test_loader = GetCifar10(128)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

train_model(
    model,
    100,
    optimizer,
    train_loader,
    test_loader
)

plt.figure(figsize=(8,5))
plt.plot(train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Baseline MobileNetV2 Training Loss')
plt.legend()
plt.grid(True)
plt.savefig('baseline_loss.png')
plt.show()

plt.figure(figsize=(8,5))
plt.plot(train_accs, label='Train Accuracy')
plt.plot(test_accs, label='Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Baseline MobileNetV2 Accuracy')
plt.legend()
plt.grid(True)
plt.savefig('baseline_accuracy.png')
plt.show()

print("Final Baseline Accuracy:", test_accs[-1], "%")
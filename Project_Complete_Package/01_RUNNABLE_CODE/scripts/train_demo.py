"""
Simplified Training Script - Quick Demo
Trains models with reduced complexity to show complete workflow
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from pathlib import Path
import json
import time
from tqdm import tqdm
from PIL import Image, ImageFile

# Allow loading of truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True

# Simple training configuration
EPOCHS = 3  # Very short for quick demo
BATCH_SIZE = 32
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"\n{'='*80}")
print("ANTIGRAVITY QUICK TRAINING DEMO")
print(f"{'='*80}\n")
print(f"Device: {DEVICE}")
print(f"Epochs: {EPOCHS}")
print(f"Batch size: {BATCH_SIZE}\n")

# Create directories
Path("checkpoints/demo").mkdir(parents=True, exist_ok=True)
Path("results/demo").mkdir(parents=True, exist_ok=True)

# Data transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load data
print("Loading dataset...")
try:
    train_dataset = datasets.ImageFolder(
        root=r"F:\Larva New model\mosquito_base_dataset\train",
        transform=transform
    )
    test_dataset = datasets.ImageFolder(
        root=r"F:\Larva New model\mosquito_base_dataset\test",
        transform=transform
    )
    eval_dataset = datasets.ImageFolder(
        root=r"F:\Larva New model\mosquito_base_dataset\eval",
        transform=transform
    )
    
    print(f"✓ Train: {len(train_dataset):,} images")
    print(f"✓ Test:  {len(test_dataset):,} images")
    print(f"✓ Eval:  {len(eval_dataset):,} images")
    print(f"✓ Classes: {len(train_dataset.classes)}")
    
    class_names = train_dataset.classes
    num_classes = len(class_names)
    
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    exit(1)

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"\n{'='*80}")
print("TRAINING SIMPLE CNN")
print(f"{'='*80}\n")

# Simple CNN model
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=7):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# Create model
model = SimpleCNN(num_classes=num_classes).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters\n")

# Training loop
best_acc = 0.0
results = {'train_acc': [], 'test_acc': [], 'train_loss': [], 'test_loss': []}

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print("-" * 40)
    
    # Training phase
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for inputs, labels in pbar:
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        train_total += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
    
    train_loss = train_loss / train_total
    train_acc = 100. * train_correct / train_total
    
    # Validation phase
    model.eval()
    test_loss = 0.0
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Validating"):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            test_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()
    
    test_loss = test_loss / test_total
    test_acc = 100. * test_correct / test_total
    
    # Save results
    results['train_acc'].append(train_acc)
    results['test_acc'].append(test_acc)
    results['train_loss'].append(train_loss)
    results['test_loss'].append(test_loss)
    
    # Print epoch summary
    print(f"\nEpoch {epoch+1} Summary:")
    print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"  Test Loss:  {test_loss:.4f} | Test Acc:  {test_acc:.2f}%")
    
    # Save best model
    if test_acc > best_acc:
        best_acc = test_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'test_acc': test_acc,
        }, 'checkpoints/demo/simple_cnn_best.pth')
        print(f"  ✓ Saved best model (acc: {test_acc:.2f}%)")

print(f"\n{'='*80}")
print("FINAL EVALUATION")
print(f"{'='*80}\n")

# Final evaluation on eval set
model.eval()
eval_correct = 0
eval_total = 0
all_preds = []
all_labels = []

with torch.no_grad():
    for inputs, labels in tqdm(eval_loader, desc="Evaluating"):
        inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
        outputs = model(inputs)
        _, predicted = outputs.max(1)
        
        eval_total += labels.size(0)
        eval_correct += predicted.eq(labels).sum().item()
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

eval_acc = 100. * eval_correct / eval_total

print(f"\n✓ Final Evaluation Accuracy: {eval_acc:.2f}%")
print(f"✓ Best Test Accuracy: {best_acc:.2f}%")

# Compute confusion matrix
from sklearn.metrics import confusion_matrix, classification_report
cm = confusion_matrix(all_labels, all_preds)

print(f"\n{'='*80}")
print("CONFUSION MATRIX")
print(f"{'='*80}\n")
print(cm)

print(f"\n{'='*80}")
print("CLASSIFICATION REPORT")
print(f"{'='*80}\n")
print(classification_report(all_labels, all_preds, target_names=class_names))

# Save results
summary = {
    'model': 'SimpleCNN',
    'epochs': EPOCHS,
    'best_test_acc': float(best_acc),
    'final_eval_acc': float(eval_acc),
    'train_history': {
        'train_acc': [float(x) for x in results['train_acc']],
        'test_acc': [float(x) for x in results['test_acc']],
        'train_loss': [float(x) for x in results['train_loss']],
        'test_loss': [float(x) for x in results['test_loss']]
    },
    'confusion_matrix': cm.tolist(),
    'classes': class_names
}

with open('results/demo/training_results.json', 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\n{'='*80}")
print("TRAINING COMPLETE!")
print(f"{'='*80}\n")
print(f"✓ Best test accuracy: {best_acc:.2f}%")
print(f"✓ Final eval accuracy: {eval_acc:.2f}%")
print(f"✓ Model saved: checkpoints/demo/simple_cnn_best.pth")
print(f"✓ Results saved: results/demo/training_results.json")
print(f"\n{'='*80}\n")

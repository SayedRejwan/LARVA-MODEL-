"""
COMPLETE ANTIGRAVITY TRAINING PIPELINE
Trains EfficientNet-B6, ResNet-18, Custom CNN, and Fusion Model
Generates all metrics, ROC curves, confusion matrices, and visualizations
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from efficientnet_pytorch import EfficientNet
import numpy as np
from pathlib import Path
import json
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_fscore_support, accuracy_score, roc_auc_score
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

# Configuration
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 32
INDIVIDUAL_EPOCHS = 15  # Reduced from 30 for faster training
FUSION_EPOCHS = 10
LEARNING_RATE = 0.001

print("\n" + "="*100)
print(" "*35 + "ANTIGRAVITY FUSION SYSTEM")
print(" "*25 + "Complete Training with All Metrics & Visualizations")
print("="*100 + "\n")

print(f"🖥️  Device: {DEVICE}")
if DEVICE == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print(f"📦 Batch Size: {BATCH_SIZE}")
print(f"🔄 Individual Model Epochs: {INDIVIDUAL_EPOCHS}")
print(f"🔄 Fusion Model Epochs: {FUSION_EPOCHS}")
print(f"📊 Learning Rate: {LEARNING_RATE}\n")

# Create output directories
output_dirs = [
    'results/full_antigravity/efficientnet_b6',
    'results/full_antigravity/resnet18',
    'results/full_antigravity/custom_cnn',
    'results/full_antigravity/fusion',
    'checkpoints/full_antigravity/individual',
    'checkpoints/full_antigravity/fusion'
]

for dir_path in output_dirs:
    Path(dir_path).mkdir(parents=True, exist_ok=True)

print("✅ Output directories created\n")

# ============================================================================
# DATA LOADING
# ============================================================================

print("="*100)
print("PHASE 1: DATA LOADING")
print("="*100 + "\n")

# Data transforms
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load datasets
print("Loading datasets...")
train_dataset = datasets.ImageFolder(
    root=r"F:\Larva New model\mosquito_base_dataset\train",
    transform=train_transform
)
test_dataset = datasets.ImageFolder(
    root=r"F:\Larva New model\mosquito_base_dataset\test",
    transform=test_transform
)
eval_dataset = datasets.ImageFolder(
    root=r"F:\Larva New model\mosquito_base_dataset\eval",
    transform=test_transform
)

class_names = train_dataset.classes
num_classes = len(class_names)

print(f"\n✅ Datasets loaded successfully!")
print(f"   Train: {len(train_dataset):,} images")
print(f"   Test:  {len(test_dataset):,} images")
print(f"   Eval:  {len(eval_dataset):,} images")
print(f"   Classes ({num_classes}): {', '.join(class_names)}\n")

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ============================================================================
# MODEL DEFINITIONS
# ============================================================================

class CustomCNN(nn.Module):
    """Simple CNN for from-scratch learning"""
    def __init__(self, num_classes=7):
        super(CustomCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class FusionModel(nn.Module):
    """Late fusion combining three models"""
    def __init__(self, effnet, resnet, cnn, num_classes=7):
        super(FusionModel, self).__init__()
        self.effnet = effnet
        self.resnet = resnet
        self.cnn = cnn
        
        # Fusion head
        self.fusion = nn.Sequential(
            nn.Linear(num_classes * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        # Get predictions from each model
        out1 = self.effnet(x)
        out2 = self.resnet(x)
        out3 = self.cnn(x)
        
        # Concatenate
        combined = torch.cat([out1, out2, out3], dim=1)
        
        # Fusion head
        return self.fusion(combined)


# ============================================================================
# TRAINING FUNCTION
# ============================================================================

def train_model(model, train_loader, test_loader, model_name, epochs, lr=0.001):
    """Train a single model"""
    print(f"\n{'='*100}")
    print(f"TRAINING: {model_name.upper()}")
    print(f"{'='*100}\n")
    
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    
    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    start_time = time.time()
    
    for epoch in range(epochs):
        print(f"\n{'─'*100}")
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"{'─'*100}")
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Training {model_name}")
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
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*train_correct/train_total:.2f}%'
            })
        
        train_loss = train_loss / train_total
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for inputs, labels in tqdm(test_loader, desc=f"Validating {model_name}"):
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                test_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                test_total += labels.size(0)
                test_correct += predicted.eq(labels).sum().item()
        
        test_loss = test_loss / test_total
        test_acc = 100. * test_correct / test_total
        
        # Update history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        
        # Learning rate scheduling
        scheduler.step(test_acc)
        
        # Print epoch summary
        print(f"\n📊 Epoch {epoch+1} Summary:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Test Loss:  {test_loss:.4f} | Test Acc:  {test_acc:.2f}%")
        print(f"   Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_acc': test_acc,
            }, f'checkpoints/full_antigravity/individual/{model_name}_best.pth')
            print(f"   ✅ Saved best model (acc: {test_acc:.2f}%)")
    
    training_time = time.time() - start_time
    
    print(f"\n{'='*100}")
    print(f"✅ {model_name.upper()} TRAINING COMPLETE!")
    print(f"   Best Test Accuracy: {best_acc:.2f}%")
    print(f"   Training Time: {training_time/60:.2f} minutes")
    print(f"{'='*100}\n")
    
    return model, history, best_acc, training_time


# ============================================================================
# EVALUATION FUNCTION
# ============================================================================

def evaluate_model(model, eval_loader, class_names, model_name, save_dir):
    """Complete evaluation with all metrics and visualizations"""
    print(f"\n{'='*100}")
    print(f"EVALUATING: {model_name.upper()}")
    print(f"{'='*100}\n")
    
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(eval_loader, desc=f"Evaluating {model_name}"):
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted')
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
        all_labels, all_preds, average=None
    )
    
    # ROC-AUC
    y_bin = label_binarize(all_labels, classes=range(num_classes))
    roc_auc_per_class = []
    for i in range(num_classes):
        if len(np.unique(y_bin[:, i])) > 1:
            roc_auc_per_class.append(roc_auc_score(y_bin[:, i], all_probs[:, i]))
        else:
            roc_auc_per_class.append(0.0)
    roc_auc_avg = np.mean(roc_auc_per_class)
    
    print(f"\n📊 Overall Metrics:")
    print(f"   Accuracy:  {accuracy*100:.2f}%")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1-Score:  {f1:.4f}")
    print(f"   ROC-AUC:   {roc_auc_avg:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Plot Confusion Matrix (Raw)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title(f'{model_name.upper()} - Confusion Matrix (Raw Counts)', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{model_name}_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot Confusion Matrix (Normalized)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Percentage'})
    plt.title(f'{model_name.upper()} - Confusion Matrix (Normalized)', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{model_name}_confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot ROC Curves
    plt.figure(figsize=(14, 10))
    colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
    
    for i, (class_name, color) in enumerate(zip(class_names, colors)):
        if len(np.unique(y_bin[:, i])) > 1:
            fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, color=color, lw=2, 
                    label=f'{class_name} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'{model_name.upper()} - ROC Curves (One-vs-Rest)', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{model_name}_roc_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot Per-Class Metrics
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    x = np.arange(len(class_names))
    width = 0.6
    
    # Precision
    axes[0].bar(x, precision_per_class, width, color='steelblue', alpha=0.8)
    axes[0].set_ylabel('Precision', fontsize=12)
    axes[0].set_title('Precision per Class', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(class_names, rotation=45, ha='right')
    axes[0].set_ylim([0, 1.0])
    axes[0].grid(axis='y', alpha=0.3)
    
    # Recall
    axes[1].bar(x, recall_per_class, width, color='coral', alpha=0.8)
    axes[1].set_ylabel('Recall', fontsize=12)
    axes[1].set_title('Recall per Class', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(class_names, rotation=45, ha='right')
    axes[1].set_ylim([0, 1.0])
    axes[1].grid(axis='y', alpha=0.3)
    
    # F1-Score
    axes[2].bar(x, f1_per_class, width, color='mediumseagreen', alpha=0.8)
    axes[2].set_ylabel('F1-Score', fontsize=12)
    axes[2].set_title('F1-Score per Class', fontsize=14, fontweight='bold')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(class_names, rotation=45, ha='right')
    axes[2].set_ylim([0, 1.0])
    axes[2].grid(axis='y', alpha=0.3)
    
    plt.suptitle(f'{model_name.upper()} - Per-Class Performance Metrics', 
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{model_name}_per_class_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Confidence Distribution
    correct_mask = all_preds == all_labels
    correct_conf = np.max(all_probs[correct_mask], axis=1)
    incorrect_conf = np.max(all_probs[~correct_mask], axis=1)
    
    plt.figure(figsize=(12, 6))
    plt.hist(correct_conf, bins=50, alpha=0.7, label='Correct Predictions', color='green', edgecolor='black')
    plt.hist(incorrect_conf, bins=50, alpha=0.7, label='Incorrect Predictions', color='red', edgecolor='black')
    plt.xlabel('Confidence', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(f'{model_name.upper()} - Confidence Distribution', fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{model_name}_confidence_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save metrics to JSON
    metrics = {
        'model_name': model_name,
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc_avg),
        'per_class': {
            'precision': precision_per_class.tolist(),
            'recall': recall_per_class.tolist(),
            'f1_score': f1_per_class.tolist(),
            'roc_auc': roc_auc_per_class
        },
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_normalized': cm_normalized.tolist(),
        'class_names': class_names,
        'mean_confidence_correct': float(np.mean(correct_conf)),
        'mean_confidence_incorrect': float(np.mean(incorrect_conf))
    }
    
    with open(f'{save_dir}/{model_name}_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✅ Evaluation complete! Results saved to: {save_dir}/")
    print(f"   - Confusion matrices (raw & normalized)")
    print(f"   - ROC curves")
    print(f"   - Per-class metrics")
    print(f"   - Confidence distribution")
    print(f"   - Metrics JSON\n")
    
    return metrics


# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def main():
    """Run complete training pipeline"""
    
    pipeline_start = time.time()
    
    # ========================================================================
    # PHASE 2: TRAIN INDIVIDUAL MODELS
    # ========================================================================
    
    print("\n" + "="*100)
    print("PHASE 2: TRAINING INDIVIDUAL MODELS")
    print("="*100 + "\n")
    
    individual_models = {}
    
    # 1. EfficientNet-B6
    print(f"\n{'█'*100}")
    print(f"{'█'*100}")
    print(f"█{' '*40}[1/3] EFFICIENTNET-B6{' '*40}█")
    print(f"{'█'*100}")
    print(f"{'█'*100}\n")
    
    effnet = EfficientNet.from_pretrained('efficientnet-b6', num_classes=num_classes)
    effnet, effnet_history, effnet_best_acc, effnet_time = train_model(
        effnet, train_loader, test_loader, 'efficientnet_b6', INDIVIDUAL_EPOCHS
    )
    individual_models['efficientnet_b6'] = (effnet, effnet_history, effnet_best_acc, effnet_time)
    
    # 2. ResNet-18
    print(f"\n{'█'*100}")
    print(f"{'█'*100}")
    print(f"█{' '*43}[2/3] RESNET-18{' '*43}█")
    print(f"{'█'*100}")
    print(f"{'█'*100}\n")
    
    resnet = models.resnet18(pretrained=True)
    resnet.fc = nn.Linear(resnet.fc.in_features, num_classes)
    resnet, resnet_history, resnet_best_acc, resnet_time = train_model(
        resnet, train_loader, test_loader, 'resnet18', INDIVIDUAL_EPOCHS
    )
    individual_models['resnet18'] = (resnet, resnet_history, resnet_best_acc, resnet_time)
    
    # 3. Custom CNN
    print(f"\n{'█'*100}")
    print(f"{'█'*100}")
    print(f"█{' '*42}[3/3] CUSTOM CNN{' '*43}█")
    print(f"{'█'*100}")
    print(f"{'█'*100}\n")
    
    cnn = CustomCNN(num_classes=num_classes)
    cnn, cnn_history, cnn_best_acc, cnn_time = train_model(
        cnn, train_loader, test_loader, 'custom_cnn', INDIVIDUAL_EPOCHS
    )
    individual_models['custom_cnn'] = (cnn, cnn_history, cnn_best_acc, cnn_time)
    
    # ========================================================================
    # PHASE 3: TRAIN FUSION MODEL
    # ========================================================================
    
    print("\n" + "="*100)
    print("PHASE 3: TRAINING FUSION MODEL")
    print("="*100 + "\n")
    
    print(f"\n{'█'*100}")
    print(f"{'█'*100}")
    print(f"█{' '*40}FUSION MODEL TRAINING{' '*39}█")
    print(f"{'█'*100}")
    print(f"{'█'*100}\n")
    
    # Create fusion model
    fusion = FusionModel(effnet, resnet, cnn, num_classes=num_classes)
    
    # Freeze individual models initially
    for param in fusion.effnet.parameters():
        param.requires_grad = False
    for param in fusion.resnet.parameters():
        param.requires_grad = False
    for param in fusion.cnn.parameters():
        param.requires_grad = False
    
    fusion, fusion_history, fusion_best_acc, fusion_time = train_model(
        fusion, train_loader, test_loader, 'fusion', FUSION_EPOCHS, lr=0.001
    )
    
    # ========================================================================
    # PHASE 4: COMPREHENSIVE EVALUATION
    # ========================================================================
    
    print("\n" + "="*100)
    print("PHASE 4: COMPREHENSIVE EVALUATION")
    print("="*100 + "\n")
    
    all_metrics = {}
    
    # Evaluate each model
    for model_name, (model, _, _, _) in individual_models.items():
        save_dir = f'results/full_antigravity/{model_name}'
        all_metrics[model_name] = evaluate_model(
            model, eval_loader, class_names, model_name, save_dir
        )
    
    # Evaluate fusion
    all_metrics['fusion'] = evaluate_model(
        fusion, eval_loader, class_names, 'fusion', 'results/full_antigravity/fusion'
    )
    
    # ========================================================================
    # PHASE 5: FINAL SUMMARY
    # ========================================================================
    
    pipeline_time = time.time() - pipeline_start
    
    print("\n" + "="*100)
    print("="*100)
    print(f"{'█'*100}")
    print(f"█{' '*35}TRAINING COMPLETE!{' '*46}█")
    print(f"{'█'*100}")
    print("="*100)
    print("="*100 + "\n")
    
    # Comparison table
    print("\n📊 FINAL MODEL COMPARISON\n")
    print("="*100)
    print(f"{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'ROC-AUC':<12}")
    print("="*100)
    
    for model_name in ['efficientnet_b6', 'resnet18', 'custom_cnn', 'fusion']:
        m = all_metrics[model_name]
        print(f"{model_name:<20} {m['accuracy']*100:<12.2f} {m['precision']:<12.4f} "
              f"{m['recall']:<12.4f} {m['f1_score']:<12.4f} {m['roc_auc']:<12.4f}")
    
    print("="*100 + "\n")
    
    # Calculate improvement
    best_individual = max(
        all_metrics['efficientnet_b6']['accuracy'],
        all_metrics['resnet18']['accuracy'],
        all_metrics['custom_cnn']['accuracy']
    )
    fusion_acc = all_metrics['fusion']['accuracy']
    improvement = (fusion_acc - best_individual) * 100
    
    print(f"🎯 Fusion Improvement: +{improvement:.2f}% over best individual model\n")
    
    # Training time summary
    print("⏱️  Training Time Summary:")
    print(f"   EfficientNet-B6: {individual_models['efficientnet_b6'][3]/60:.2f} minutes")
    print(f"   ResNet-18:       {individual_models['resnet18'][3]/60:.2f} minutes")
    print(f"   Custom CNN:      {individual_models['custom_cnn'][3]/60:.2f} minutes")
    print(f"   Fusion:          {fusion_time/60:.2f} minutes")
    print(f"   Total:           {pipeline_time/60:.2f} minutes ({pipeline_time/3600:.2f} hours)\n")
    
    # Save complete summary
    summary = {
        'training_config': {
            'individual_epochs': INDIVIDUAL_EPOCHS,
            'fusion_epochs': FUSION_EPOCHS,
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'device': DEVICE
        },
        'models': {
            'efficientnet_b6': {
                'accuracy': all_metrics['efficientnet_b6']['accuracy'],
                'roc_auc': all_metrics['efficientnet_b6']['roc_auc'],
                'training_time_minutes': individual_models['efficientnet_b6'][3]/60
            },
            'resnet18': {
                'accuracy': all_metrics['resnet18']['accuracy'],
                'roc_auc': all_metrics['resnet18']['roc_auc'],
                'training_time_minutes': individual_models['resnet18'][3]/60
            },
            'custom_cnn': {
                'accuracy': all_metrics['custom_cnn']['accuracy'],
                'roc_auc': all_metrics['custom_cnn']['roc_auc'],
                'training_time_minutes': individual_models['custom_cnn'][3]/60
            },
            'fusion': {
                'accuracy': all_metrics['fusion']['accuracy'],
                'roc_auc': all_metrics['fusion']['roc_auc'],
                'improvement_percent': improvement,
                'training_time_minutes': fusion_time/60
            }
        },
        'total_pipeline_time_minutes': pipeline_time/60,
        'class_names': class_names
    }
    
    with open('results/full_antigravity/complete_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("📁 All results saved to: results/full_antigravity/")
    print("   ✅ Model checkpoints")
    print("   ✅ Confusion matrices (raw & normalized)")
    print("   ✅ ROC-AUC curves")
    print("   ✅ Per-class metrics")
    print("   ✅ Confidence distributions")
    print("   ✅ Complete metrics (JSON)")
    print("   ✅ Pipeline summary\n")
    
    print("="*100)
    print("🎉 ANTIGRAVITY TRAINING PIPELINE COMPLETE!")
    print("="*100 + "\n")


if __name__ == "__main__":
    main()

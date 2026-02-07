"""
QUICK EVALUATION - Generate all visualizations from existing checkpoint
This will create all ROC curves, confusion matrices, and metrics WITHOUT retraining
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from efficientnet_pytorch import EfficientNet
import numpy as np
from pathlib import Path
import json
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

print("\n" + "="*100)
print(" "*30 + "QUICK EVALUATION FROM CHECKPOINT")
print(" "*25 + "Generating All Visualizations & Metrics")
print("="*100 + "\n")

# Setup
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 32

print(f"🖥️  Device: {DEVICE}")
if DEVICE == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}\n")

# Create output directory
output_dir = Path('results/full_antigravity/efficientnet_b6')
output_dir.mkdir(parents=True, exist_ok=True)

# Load data
print("Loading evaluation dataset...")
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

eval_dataset = datasets.ImageFolder(
    root=r"F:\Larva New model\mosquito_base_dataset\eval",
    transform=test_transform
)

class_names = eval_dataset.classes
num_classes = len(class_names)

print(f"✅ Dataset loaded: {len(eval_dataset):,} images")
print(f"   Classes ({num_classes}): {', '.join(class_names)}\n")

eval_loader = DataLoader(eval_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# Load model
print("Loading EfficientNet-B6 model...")
model = EfficientNet.from_pretrained('efficientnet-b6', num_classes=num_classes)

checkpoint_path = 'checkpoints/full_antigravity/individual/efficientnet_b6_best.pth'
if Path(checkpoint_path).exists():
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded checkpoint from epoch {checkpoint['epoch']+1}")
    print(f"   Test accuracy: {checkpoint['test_acc']:.2f}%\n")
else:
    print(f"❌ Checkpoint not found at: {checkpoint_path}")
    print("   Please ensure training has created the checkpoint.")
    exit(1)

model = model.to(DEVICE)
model.eval()

# Evaluation
print("="*100)
print("RUNNING EVALUATION")
print("="*100 + "\n")

all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for inputs, labels in tqdm(eval_loader, desc="Evaluating"):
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
print("\nCalculating metrics...")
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

print(f"\n{'='*100}")
print("📊 OVERALL METRICS")
print(f"{'='*100}")
print(f"   Accuracy:  {accuracy*100:.2f}%")
print(f"   Precision: {precision:.4f}")
print(f"   Recall:    {recall:.4f}")
print(f"   F1-Score:  {f1:.4f}")
print(f"   ROC-AUC:   {roc_auc_avg:.4f}")
print(f"{'='*100}\n")

# Per-class metrics table
print("📊 PER-CLASS METRICS")
print(f"{'='*100}")
print(f"{'Class':<25} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'ROC-AUC':<12}")
print(f"{'-'*100}")
for i, cls in enumerate(class_names):
    print(f"{cls:<25} {precision_per_class[i]:<12.4f} {recall_per_class[i]:<12.4f} "
          f"{f1_per_class[i]:<12.4f} {roc_auc_per_class[i]:<12.4f}")
print(f"{'='*100}\n")

# Generate visualizations
print("="*100)
print("GENERATING VISUALIZATIONS")
print("="*100 + "\n")

# 1. Confusion Matrix (Raw)
print("[1/5] Confusion Matrix (Raw Counts)...")
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Count'}, annot_kws={'size': 10})
plt.title('EfficientNet-B6 - Confusion Matrix (Raw Counts)', fontsize=18, fontweight='bold', pad=20)
plt.ylabel('True Label', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=11)
plt.yticks(rotation=0, fontsize=11)
plt.tight_layout()
plt.savefig(f'{output_dir}/efficientnet_b6_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✅ Saved: {output_dir}/efficientnet_b6_confusion_matrix.png")

# 2. Confusion Matrix (Normalized)
print("[2/5] Confusion Matrix (Normalized)...")
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(14, 12))
sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Percentage'}, annot_kws={'size': 10})
plt.title('EfficientNet-B6 - Confusion Matrix (Normalized)', fontsize=18, fontweight='bold', pad=20)
plt.ylabel('True Label', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=11)
plt.yticks(rotation=0, fontsize=11)
plt.tight_layout()
plt.savefig(f'{output_dir}/efficientnet_b6_confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✅ Saved: {output_dir}/efficientnet_b6_confusion_matrix_normalized.png")

# 3. ROC Curves
print("[3/5] ROC-AUC Curves...")
plt.figure(figsize=(16, 12))
colors = plt.cm.tab10(np.linspace(0, 1, num_classes))

for i, (class_name, color) in enumerate(zip(class_names, colors)):
    if len(np.unique(y_bin[:, i])) > 1:
        fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=3, 
                label=f'{class_name} (AUC = {roc_auc:.3f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')
plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')
plt.title('EfficientNet-B6 - ROC Curves (One-vs-Rest)', fontsize=18, fontweight='bold', pad=20)
plt.legend(loc="lower right", fontsize=12, framealpha=0.9)
plt.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig(f'{output_dir}/efficientnet_b6_roc_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✅ Saved: {output_dir}/efficientnet_b6_roc_curves.png")

# 4. Per-Class Metrics
print("[4/5] Per-Class Metrics Bar Charts...")
fig, axes = plt.subplots(1, 3, figsize=(20, 7))

x = np.arange(len(class_names))
width = 0.6

# Precision
axes[0].bar(x, precision_per_class, width, color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.5)
axes[0].set_ylabel('Precision', fontsize=13, fontweight='bold')
axes[0].set_title('Precision per Class', fontsize=15, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(class_names, rotation=45, ha='right', fontsize=11)
axes[0].set_ylim([0, 1.0])
axes[0].grid(axis='y', alpha=0.3, linestyle='--')
axes[0].axhline(y=precision, color='r', linestyle='--', linewidth=2, label=f'Average: {precision:.3f}')
axes[0].legend()

# Recall
axes[1].bar(x, recall_per_class, width, color='coral', alpha=0.8, edgecolor='black', linewidth=1.5)
axes[1].set_ylabel('Recall', fontsize=13, fontweight='bold')
axes[1].set_title('Recall per Class', fontsize=15, fontweight='bold')
axes[1].set_xticks(x)
axes[1].set_xticklabels(class_names, rotation=45, ha='right', fontsize=11)
axes[1].set_ylim([0, 1.0])
axes[1].grid(axis='y', alpha=0.3, linestyle='--')
axes[1].axhline(y=recall, color='r', linestyle='--', linewidth=2, label=f'Average: {recall:.3f}')
axes[1].legend()

# F1-Score
axes[2].bar(x, f1_per_class, width, color='mediumseagreen', alpha=0.8, edgecolor='black', linewidth=1.5)
axes[2].set_ylabel('F1-Score', fontsize=13, fontweight='bold')
axes[2].set_title('F1-Score per Class', fontsize=15, fontweight='bold')
axes[2].set_xticks(x)
axes[2].set_xticklabels(class_names, rotation=45, ha='right', fontsize=11)
axes[2].set_ylim([0, 1.0])
axes[2].grid(axis='y', alpha=0.3, linestyle='--')
axes[2].axhline(y=f1, color='r', linestyle='--', linewidth=2, label=f'Average: {f1:.3f}')
axes[2].legend()

plt.suptitle('EfficientNet-B6 - Per-Class Performance Metrics', 
             fontsize=18, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{output_dir}/efficientnet_b6_per_class_metrics.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✅ Saved: {output_dir}/efficientnet_b6_per_class_metrics.png")

# 5. Confidence Distribution
print("[5/5] Confidence Distribution...")
correct_mask = all_preds == all_labels
correct_conf = np.max(all_probs[correct_mask], axis=1)
incorrect_conf = np.max(all_probs[~correct_mask], axis=1)

plt.figure(figsize=(14, 8))
plt.hist(correct_conf, bins=50, alpha=0.7, label=f'Correct Predictions (n={len(correct_conf):,})', 
         color='green', edgecolor='black', linewidth=1.2)
plt.hist(incorrect_conf, bins=50, alpha=0.7, label=f'Incorrect Predictions (n={len(incorrect_conf):,})', 
         color='red', edgecolor='black', linewidth=1.2)
plt.axvline(x=np.mean(correct_conf), color='darkgreen', linestyle='--', linewidth=2, 
            label=f'Mean Correct: {np.mean(correct_conf):.3f}')
plt.axvline(x=np.mean(incorrect_conf), color='darkred', linestyle='--', linewidth=2,
            label=f'Mean Incorrect: {np.mean(incorrect_conf):.3f}')
plt.xlabel('Confidence', fontsize=14, fontweight='bold')
plt.ylabel('Frequency', fontsize=14, fontweight='bold')
plt.title('EfficientNet-B6 - Confidence Distribution', fontsize=18, fontweight='bold', pad=20)
plt.legend(fontsize=12, loc='upper left')
plt.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig(f'{output_dir}/efficientnet_b6_confidence_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✅ Saved: {output_dir}/efficientnet_b6_confidence_distribution.png")

# Save metrics to JSON
print("\n[6/6] Saving metrics to JSON...")
metrics = {
    'model_name': 'efficientnet_b6',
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
    'mean_confidence_incorrect': float(np.mean(incorrect_conf)),
    'num_correct': int(len(correct_conf)),
    'num_incorrect': int(len(incorrect_conf))
}

with open(f'{output_dir}/efficientnet_b6_metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print(f"   ✅ Saved: {output_dir}/efficientnet_b6_metrics.json")

# Print classification report
print(f"\n{'='*100}")
print("CLASSIFICATION REPORT")
print(f"{'='*100}\n")
print(classification_report(all_labels, all_preds, target_names=class_names))

# Final summary
print(f"\n{'='*100}")
print("="*100)
print("🎉 EVALUATION COMPLETE!")
print("="*100)
print("="*100 + "\n")

print(f"📁 All results saved to: {output_dir}/\n")
print("Generated files:")
print(f"   ✅ efficientnet_b6_confusion_matrix.png")
print(f"   ✅ efficientnet_b6_confusion_matrix_normalized.png")
print(f"   ✅ efficientnet_b6_roc_curves.png")
print(f"   ✅ efficientnet_b6_per_class_metrics.png")
print(f"   ✅ efficientnet_b6_confidence_distribution.png")
print(f"   ✅ efficientnet_b6_metrics.json")

print(f"\n{'='*100}\n")

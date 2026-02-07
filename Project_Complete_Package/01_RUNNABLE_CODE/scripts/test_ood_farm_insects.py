"""
OUT-OF-DISTRIBUTION (OOD) TEST
Test the mosquito classifier on completely different insects (farm insects)
This will show how the model behaves on data it was NOT trained for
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
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("\n" + "="*100)
print(" "*30 + "OUT-OF-DISTRIBUTION (OOD) TEST")
print(" "*25 + "Testing Mosquito Model on Farm Insects")
print("="*100 + "\n")

# Setup
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 32

print(f"🖥️  Device: {DEVICE}")
if DEVICE == 'cuda':
    print(f"   GPU: {torch.cuda.get_device_name(0)}\n")

# Create output directory
output_dir = Path('results/ood_test_farm_insects')
output_dir.mkdir(parents=True, exist_ok=True)

# Mosquito classes (what the model was trained on)
mosquito_classes = [
    "Ae-aegypti",
    "Ae-albopictus", 
    "Ae-vexans",
    "An-tessellatus",
    "Cx-quinquefasciatus",
    "Cx-vishnui",
    "Misc"
]
num_classes = len(mosquito_classes)

print("="*100)
print("MODEL INFORMATION")
print("="*100 + "\n")
print("This model was trained to classify MOSQUITOES:")
for i, cls in enumerate(mosquito_classes):
    print(f"  Class {i}: {cls}")
print("\n" + "="*100 + "\n")

# Load OOD dataset (farm insects)
print("="*100)
print("LOADING OOD DATASET (Farm Insects)")
print("="*100 + "\n")

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

try:
    ood_dataset = datasets.ImageFolder(
        root=r"G:\Downloads\archive (2)\farm_insects",
        transform=test_transform
    )
    
    ood_classes = ood_dataset.classes
    print(f"✅ OOD Dataset loaded successfully!")
    print(f"   Total images: {len(ood_dataset):,}")
    print(f"   Number of classes: {len(ood_classes)}")
    print(f"\n   Farm insect classes:")
    for i, cls in enumerate(ood_classes):
        class_count = len([x for x in ood_dataset.imgs if x[1] == i])
        print(f"     {i+1:2d}. {cls:<40} ({class_count:,} images)")
    
except Exception as e:
    print(f"❌ Error loading OOD dataset: {e}")
    exit(1)

ood_loader = DataLoader(ood_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print("\n" + "="*100 + "\n")

# Load trained mosquito model
print("="*100)
print("LOADING TRAINED MOSQUITO MODEL")
print("="*100 + "\n")

model = EfficientNet.from_pretrained('efficientnet-b6', num_classes=num_classes)

checkpoint_path = 'checkpoints/full_antigravity/individual/efficientnet_b6_best.pth'
if Path(checkpoint_path).exists():
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded mosquito classifier checkpoint")
    print(f"   Trained epoch: {checkpoint['epoch']+1}")
    print(f"   Mosquito test accuracy: {checkpoint['test_acc']:.2f}%")
else:
    print(f"❌ Checkpoint not found at: {checkpoint_path}")
    exit(1)

model = model.to(DEVICE)
model.eval()

print("\n" + "="*100 + "\n")

# Run predictions on OOD data
print("="*100)
print("RUNNING PREDICTIONS ON FARM INSECTS")
print("="*100 + "\n")

print("⚠️  IMPORTANT: The model will try to classify farm insects as mosquitoes!")
print("   This is expected - we're testing OOD behavior.\n")

all_preds = []
all_true_labels = []
all_probs = []
all_max_probs = []

with torch.no_grad():
    for inputs, labels in tqdm(ood_loader, desc="Predicting"):
        inputs = inputs.to(DEVICE)
        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1)
        max_probs, predicted = probs.max(1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_true_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
        all_max_probs.extend(max_probs.cpu().numpy())

all_preds = np.array(all_preds)
all_true_labels = np.array(all_true_labels)
all_probs = np.array(all_probs)
all_max_probs = np.array(all_max_probs)

print("\n" + "="*100 + "\n")

# Analyze results
print("="*100)
print("OOD ANALYSIS RESULTS")
print("="*100 + "\n")

# 1. Prediction distribution
print("1. WHAT DID THE MODEL PREDICT?")
print("-"*100)
print(f"\nThe model tried to classify {len(all_preds):,} farm insect images as mosquitoes:\n")

pred_counts = np.bincount(all_preds, minlength=num_classes)
for i, cls in enumerate(mosquito_classes):
    count = pred_counts[i]
    percentage = 100 * count / len(all_preds)
    print(f"  Predicted as {cls:<25} : {count:>6,} times ({percentage:>5.2f}%)")

print("\n" + "-"*100 + "\n")

# 2. Confidence analysis
print("2. HOW CONFIDENT WAS THE MODEL?")
print("-"*100)

mean_confidence = np.mean(all_max_probs)
median_confidence = np.median(all_max_probs)
low_conf_count = np.sum(all_max_probs < 0.5)
high_conf_count = np.sum(all_max_probs > 0.9)

print(f"\nConfidence statistics:")
print(f"  Mean confidence:     {mean_confidence:.4f} ({mean_confidence*100:.2f}%)")
print(f"  Median confidence:   {median_confidence:.4f} ({median_confidence*100:.2f}%)")
print(f"  Min confidence:      {np.min(all_max_probs):.4f}")
print(f"  Max confidence:      {np.max(all_max_probs):.4f}")
print(f"\nConfidence distribution:")
print(f"  Low confidence (<50%):   {low_conf_count:,} images ({100*low_conf_count/len(all_max_probs):.2f}%)")
print(f"  High confidence (>90%):  {high_conf_count:,} images ({100*high_conf_count/len(all_max_probs):.2f}%)")

print("\n" + "-"*100 + "\n")

# 3. Per-class OOD analysis
print("3. WHICH FARM INSECTS CONFUSED THE MODEL?")
print("-"*100)
print(f"\n{'Farm Insect':<40} {'Most Predicted As':<25} {'Avg Confidence'}")
print("-"*100)

for i, ood_cls in enumerate(ood_classes):
    mask = all_true_labels == i
    if np.sum(mask) > 0:
        preds_for_class = all_preds[mask]
        probs_for_class = all_max_probs[mask]
        
        most_common_pred = np.bincount(preds_for_class).argmax()
        avg_conf = np.mean(probs_for_class)
        
        print(f"{ood_cls:<40} {mosquito_classes[most_common_pred]:<25} {avg_conf:.4f}")

print("\n" + "="*100 + "\n")

# Generate visualizations
print("="*100)
print("GENERATING VISUALIZATIONS")
print("="*100 + "\n")

# 1. Confusion matrix (OOD classes vs predicted mosquito classes)
print("[1/4] OOD Confusion Matrix...")
cm = confusion_matrix(all_true_labels, all_preds)

plt.figure(figsize=(16, 14))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
            xticklabels=mosquito_classes, yticklabels=ood_classes,
            cbar_kws={'label': 'Count'})
plt.title('OOD Test: Farm Insects → Mosquito Predictions', fontsize=18, fontweight='bold', pad=20)
plt.ylabel('True Class (Farm Insects)', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Class (Mosquitoes)', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(f'{output_dir}/ood_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✅ Saved: {output_dir}/ood_confusion_matrix.png")

# 2. Confidence distribution
print("[2/4] Confidence Distribution...")
plt.figure(figsize=(14, 8))
plt.hist(all_max_probs, bins=50, alpha=0.7, color='orange', edgecolor='black', linewidth=1.2)
plt.axvline(x=mean_confidence, color='red', linestyle='--', linewidth=2, 
            label=f'Mean: {mean_confidence:.3f}')
plt.axvline(x=median_confidence, color='blue', linestyle='--', linewidth=2,
            label=f'Median: {median_confidence:.3f}')
plt.xlabel('Confidence', fontsize=14, fontweight='bold')
plt.ylabel('Frequency', fontsize=14, fontweight='bold')
plt.title('OOD Test: Model Confidence on Farm Insects', fontsize=18, fontweight='bold', pad=20)
plt.legend(fontsize=12)
plt.grid(alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig(f'{output_dir}/ood_confidence_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✅ Saved: {output_dir}/ood_confidence_distribution.png")

# 3. Prediction distribution
print("[3/4] Prediction Distribution...")
plt.figure(figsize=(14, 8))
x = np.arange(len(mosquito_classes))
plt.bar(x, pred_counts, color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.5)
plt.xlabel('Predicted Mosquito Class', fontsize=14, fontweight='bold')
plt.ylabel('Number of Farm Insect Images', fontsize=14, fontweight='bold')
plt.title('OOD Test: How Farm Insects Were Classified', fontsize=18, fontweight='bold', pad=20)
plt.xticks(x, mosquito_classes, rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig(f'{output_dir}/ood_prediction_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✅ Saved: {output_dir}/ood_prediction_distribution.png")

# 4. Per-class confidence
print("[4/4] Per-Class Confidence...")
avg_conf_per_ood_class = []
for i in range(len(ood_classes)):
    mask = all_true_labels == i
    if np.sum(mask) > 0:
        avg_conf_per_ood_class.append(np.mean(all_max_probs[mask]))
    else:
        avg_conf_per_ood_class.append(0)

plt.figure(figsize=(14, 8))
x = np.arange(len(ood_classes))
plt.bar(x, avg_conf_per_ood_class, color='coral', alpha=0.8, edgecolor='black', linewidth=1.5)
plt.axhline(y=mean_confidence, color='red', linestyle='--', linewidth=2, 
            label=f'Overall Mean: {mean_confidence:.3f}')
plt.xlabel('Farm Insect Class', fontsize=14, fontweight='bold')
plt.ylabel('Average Confidence', fontsize=14, fontweight='bold')
plt.title('OOD Test: Model Confidence per Farm Insect Class', fontsize=18, fontweight='bold', pad=20)
plt.xticks(x, ood_classes, rotation=45, ha='right')
plt.ylim([0, 1.0])
plt.legend(fontsize=12)
plt.grid(axis='y', alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig(f'{output_dir}/ood_per_class_confidence.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"   ✅ Saved: {output_dir}/ood_per_class_confidence.png")

# Save results to JSON
print("\n[5/5] Saving results to JSON...")
results = {
    'test_type': 'Out-of-Distribution (OOD)',
    'model': 'EfficientNet-B6 (trained on mosquitoes)',
    'ood_dataset': 'Farm Insects',
    'num_ood_images': int(len(all_preds)),
    'num_ood_classes': len(ood_classes),
    'ood_classes': ood_classes,
    'mosquito_classes': mosquito_classes,
    'prediction_distribution': {
        mosquito_classes[i]: int(pred_counts[i]) for i in range(len(mosquito_classes))
    },
    'confidence_stats': {
        'mean': float(mean_confidence),
        'median': float(median_confidence),
        'min': float(np.min(all_max_probs)),
        'max': float(np.max(all_max_probs)),
        'low_confidence_count': int(low_conf_count),
        'high_confidence_count': int(high_conf_count)
    },
    'per_ood_class': {
        ood_classes[i]: {
            'most_predicted_as': mosquito_classes[np.bincount(all_preds[all_true_labels == i]).argmax()],
            'avg_confidence': float(np.mean(all_max_probs[all_true_labels == i]))
        } for i in range(len(ood_classes)) if np.sum(all_true_labels == i) > 0
    },
    'confusion_matrix': cm.tolist()
}

with open(f'{output_dir}/ood_test_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f"   ✅ Saved: {output_dir}/ood_test_results.json")

# Final summary
print("\n" + "="*100)
print("="*100)
print("🎉 OOD TEST COMPLETE!")
print("="*100)
print("="*100 + "\n")

print(f"📁 All results saved to: {output_dir}/\n")
print("Generated files:")
print(f"   ✅ ood_confusion_matrix.png")
print(f"   ✅ ood_confidence_distribution.png")
print(f"   ✅ ood_prediction_distribution.png")
print(f"   ✅ ood_per_class_confidence.png")
print(f"   ✅ ood_test_results.json")

print("\n" + "="*100)
print("INTERPRETATION")
print("="*100 + "\n")

print("What this test shows:\n")

if mean_confidence < 0.7:
    print("✅ GOOD: Model shows LOW confidence on OOD data")
    print("   The model 'knows' these are not mosquitoes!")
    print("   This indicates good generalization and calibration.\n")
elif mean_confidence < 0.85:
    print("⚠️  MODERATE: Model shows MEDIUM confidence on OOD data")
    print("   The model is somewhat uncertain about these images.")
    print("   This is acceptable but could be better.\n")
else:
    print("❌ WARNING: Model shows HIGH confidence on OOD data")
    print("   The model is overconfident on non-mosquito images!")
    print("   This suggests the model may not generalize well.\n")

print("Expected behavior:")
print("  - Low confidence (<70%) = Model knows it's seeing something different")
print("  - High confidence (>90%) = Model is overconfident/overfitted")

print("\n" + "="*100 + "\n")

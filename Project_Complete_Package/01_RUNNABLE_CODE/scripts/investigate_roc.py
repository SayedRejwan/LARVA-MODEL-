"""
Investigate why ROC-AUC is so high (near 1.0)
Check for potential data leakage or other issues
"""

import json
from pathlib import Path
import numpy as np

print("\n" + "="*100)
print("INVESTIGATING HIGH ROC-AUC SCORES")
print("="*100 + "\n")

# Load metrics
with open('results/full_antigravity/efficientnet_b6/efficientnet_b6_metrics.json', 'r') as f:
    metrics = json.load(f)

print("1. ROC-AUC SCORES")
print("="*100)
for i, cls in enumerate(metrics['class_names']):
    roc_auc = metrics['per_class']['roc_auc'][i]
    print(f"{cls:<30} ROC-AUC: {roc_auc:.6f}")

print(f"\nOverall ROC-AUC: {metrics['roc_auc']:.6f}")
print("="*100 + "\n")

# Check confusion matrix
cm = np.array(metrics['confusion_matrix'])
total_samples = cm.sum()
correct = np.trace(cm)
incorrect = total_samples - correct

print("2. CONFUSION MATRIX ANALYSIS")
print("="*100)
print(f"Total samples: {total_samples}")
print(f"Correct: {correct} ({100*correct/total_samples:.2f}%)")
print(f"Incorrect: {incorrect} ({100*incorrect/total_samples:.2f}%)")
print("\nConfusion Matrix:")
print(cm)
print("="*100 + "\n")

# Check for potential issues
print("3. POTENTIAL ISSUES CHECK")
print("="*100)

issues_found = []

# Issue 1: Too few errors
if incorrect < 100:
    issues_found.append(f"VERY FEW ERRORS: Only {incorrect} errors out of {total_samples} samples")
    print(f"[!] VERY FEW ERRORS: Only {incorrect} errors out of {total_samples} samples")
    print(f"    This can lead to near-perfect ROC-AUC scores")

# Issue 2: Check if any class has perfect classification
for i, cls in enumerate(metrics['class_names']):
    class_total = cm[i].sum()
    class_correct = cm[i][i]
    class_errors = class_total - class_correct
    
    if class_errors == 0:
        issues_found.append(f"PERFECT CLASS: {cls} has 0 errors")
        print(f"[!] PERFECT CLASS: {cls} has {class_correct}/{class_total} correct (100%)")
    elif class_errors < 5:
        issues_found.append(f"NEAR-PERFECT CLASS: {cls} has only {class_errors} errors")
        print(f"[!] NEAR-PERFECT CLASS: {cls} has only {class_errors} errors")

# Issue 3: Check eval set size
eval_size = total_samples
expected_size = 6145  # 10% of 61,392

if eval_size != expected_size:
    issues_found.append(f"EVAL SET SIZE MISMATCH: Got {eval_size}, expected {expected_size}")
    print(f"[!] EVAL SET SIZE MISMATCH: Got {eval_size}, expected {expected_size}")
else:
    print(f"[OK] Eval set size correct: {eval_size}")

# Issue 4: Check for data leakage indicators
print("\n[CHECKING] Data leakage indicators...")

# If accuracy is TOO high (>99%), it's suspicious
if metrics['accuracy'] > 0.99:
    issues_found.append(f"SUSPICIOUSLY HIGH ACCURACY: {metrics['accuracy']*100:.2f}%")
    print(f"[!] SUSPICIOUSLY HIGH ACCURACY: {metrics['accuracy']*100:.2f}%")
    print(f"    For 7-class classification, >99% is unusual")

# If ROC-AUC is TOO close to 1.0
if metrics['roc_auc'] > 0.999:
    issues_found.append(f"SUSPICIOUSLY HIGH ROC-AUC: {metrics['roc_auc']:.6f}")
    print(f"[!] SUSPICIOUSLY HIGH ROC-AUC: {metrics['roc_auc']:.6f}")
    print(f"    ROC-AUC > 0.999 suggests potential issues")

print("\n" + "="*100 + "\n")

# Recommendations
print("4. POSSIBLE CAUSES")
print("="*100)

print("\nPossible reasons for ROC-AUC ≈ 1.0:\n")

print("A. DATA LEAKAGE (Most Likely)")
print("   - Eval images might overlap with training set")
print("   - Same images in train and eval (different augmentations)")
print("   - Model has 'seen' these images before")
print("   Solution: Verify train/eval split is truly separate\n")

print("B. TASK IS TOO EASY")
print("   - Mosquito species are VERY visually distinct")
print("   - High-quality, clear images")
print("   - EfficientNet-B6 is extremely powerful")
print("   This might be legitimate!\n")

print("C. EVAL SET IS TOO SMALL OR BIASED")
print("   - Only 6,145 images")
print("   - Might not represent full distribution")
print("   - Could be easier subset")
print("   Solution: Test on completely different dataset\n")

print("D. MODEL OVERFITTING")
print("   - Model memorized training data")
print("   - Generalizes too well to similar data")
print("   - But OOD test showed ~80% confidence (moderate)")
print("   This is less likely given OOD results\n")

print("="*100 + "\n")

# Verification steps
print("5. VERIFICATION STEPS")
print("="*100)

print("\nTo determine if this is legitimate or data leakage:\n")

print("STEP 1: Check for duplicate images")
print("   - Compare train and eval image hashes")
print("   - Look for identical files")
print("   - Check if images are just augmented versions\n")

print("STEP 2: Test on completely new data")
print("   - Get fresh mosquito images from different source")
print("   - Should see accuracy drop to 85-95%")
print("   - If still >98%, task might just be easy\n")

print("STEP 3: Check dataset split code")
print("   - Verify random seed was used")
print("   - Ensure no overlap between splits")
print("   - Review split_base_dataset.py\n")

print("STEP 4: Cross-validation")
print("   - Train on different splits")
print("   - If all splits give >98%, it's legitimate")
print("   - If only this split is high, it's suspicious\n")

print("="*100 + "\n")

# Final verdict
print("6. VERDICT")
print("="*100 + "\n")

if len(issues_found) > 3:
    print("VERDICT: HIGHLY SUSPICIOUS")
    print("\nMultiple red flags detected:")
    for issue in issues_found:
        print(f"  - {issue}")
    print("\nRECOMMENDATION: Investigate data leakage immediately!")
    print("Most likely cause: Train/eval overlap")
    
elif len(issues_found) > 0:
    print("VERDICT: NEEDS INVESTIGATION")
    print("\nSome concerns detected:")
    for issue in issues_found:
        print(f"  - {issue}")
    print("\nRECOMMENDATION: Verify dataset split and test on new data")
    print("Could be legitimate but should be verified")
    
else:
    print("VERDICT: LIKELY LEGITIMATE")
    print("\nNo major red flags detected")
    print("High performance might be due to:")
    print("  - Very distinct visual features")
    print("  - High-quality dataset")
    print("  - Powerful model (EfficientNet-B6)")

print("\n" + "="*100 + "\n")

# Save investigation report
report = {
    'roc_auc_scores': metrics['per_class']['roc_auc'],
    'overall_roc_auc': metrics['roc_auc'],
    'accuracy': metrics['accuracy'],
    'total_samples': int(total_samples),
    'correct': int(correct),
    'incorrect': int(incorrect),
    'issues_found': issues_found,
    'verdict': 'NEEDS_INVESTIGATION' if len(issues_found) > 0 else 'LIKELY_LEGITIMATE'
}

with open('results/full_antigravity/efficientnet_b6/roc_investigation.json', 'w') as f:
    json.dump(report, f, indent=2)

print("Investigation report saved to:")
print("results/full_antigravity/efficientnet_b6/roc_investigation.json\n")

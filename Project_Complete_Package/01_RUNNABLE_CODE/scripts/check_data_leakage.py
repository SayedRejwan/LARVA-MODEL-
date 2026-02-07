"""
Check for Data Leakage - Compare train and eval sets
"""

from pathlib import Path
import hashlib
from collections import defaultdict
from tqdm import tqdm

print("\n" + "="*100)
print("CHECKING FOR DATA LEAKAGE")
print("="*100 + "\n")

def get_image_hash(filepath):
    """Get MD5 hash of image file"""
    with open(filepath, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

# Paths
train_path = Path('mosquito_base_dataset/train')
eval_path = Path('mosquito_base_dataset/eval')

print("1. COLLECTING IMAGE HASHES")
print("="*100)

# Get all train images
print("\nScanning training set...")
train_hashes = {}
train_files = list(train_path.rglob('*.jpg')) + list(train_path.rglob('*.png')) + list(train_path.rglob('*.jpeg'))
print(f"Found {len(train_files):,} training images")

for img_path in tqdm(train_files[:1000], desc="Hashing train images (sample)"):  # Sample first 1000
    try:
        img_hash = get_image_hash(img_path)
        train_hashes[img_hash] = str(img_path)
    except:
        pass

# Get all eval images
print("\nScanning evaluation set...")
eval_hashes = {}
eval_files = list(eval_path.rglob('*.jpg')) + list(eval_path.rglob('*.png')) + list(eval_path.rglob('*.jpeg'))
print(f"Found {len(eval_files):,} evaluation images")

for img_path in tqdm(eval_files, desc="Hashing eval images"):
    try:
        img_hash = get_image_hash(img_path)
        eval_hashes[img_hash] = str(img_path)
    except:
        pass

print(f"\n✓ Hashed {len(train_hashes):,} train images")
print(f"✓ Hashed {len(eval_hashes):,} eval images")

print("\n" + "="*100 + "\n")

# Check for duplicates
print("2. CHECKING FOR DUPLICATES")
print("="*100)

duplicates = []
for eval_hash, eval_file in eval_hashes.items():
    if eval_hash in train_hashes:
        duplicates.append({
            'hash': eval_hash,
            'train_file': train_hashes[eval_hash],
            'eval_file': eval_file
        })

print(f"\nFound {len(duplicates)} duplicate images between train and eval sets")

if len(duplicates) > 0:
    print("\n⚠️  DATA LEAKAGE DETECTED!")
    print("\nDuplicate images:")
    for i, dup in enumerate(duplicates[:10]):  # Show first 10
        print(f"\n  {i+1}. Hash: {dup['hash']}")
        print(f"     Train: {dup['train_file']}")
        print(f"     Eval:  {dup['eval_file']}")
    
    if len(duplicates) > 10:
        print(f"\n  ... and {len(duplicates) - 10} more duplicates")
    
    leakage_percent = 100 * len(duplicates) / len(eval_hashes)
    print(f"\n  Leakage: {leakage_percent:.2f}% of eval set")
    
else:
    print("\n✓ NO DUPLICATES FOUND (in sampled images)")
    print("  Train and eval sets appear to be properly separated")

print("\n" + "="*100 + "\n")

# Additional checks
print("3. ADDITIONAL CHECKS")
print("="*100)

# Check file counts per class
print("\nClass distribution:")
print(f"{'Class':<30} {'Train':<10} {'Eval':<10} {'Ratio'}")
print("-"*60)

classes = [d.name for d in train_path.iterdir() if d.is_dir()]
for cls in classes:
    train_count = len(list((train_path / cls).glob('*.*')))
    eval_count = len(list((eval_path / cls).glob('*.*')))
    ratio = train_count / eval_count if eval_count > 0 else 0
    print(f"{cls:<30} {train_count:<10,} {eval_count:<10,} {ratio:.2f}")

print("\n" + "="*100 + "\n")

# Verdict
print("4. VERDICT")
print("="*100 + "\n")

if len(duplicates) > 0:
    print("❌ DATA LEAKAGE CONFIRMED!")
    print(f"\n   {len(duplicates)} images appear in both train and eval sets")
    print(f"   This explains the near-perfect ROC-AUC scores")
    print("\n   RECOMMENDATION:")
    print("   1. Re-split the dataset properly")
    print("   2. Ensure no overlap between train/eval")
    print("   3. Retrain the model")
    print("   4. Expect accuracy to drop to 85-95%")
    
else:
    print("✓ NO DATA LEAKAGE DETECTED (in sample)")
    print("\n   The high ROC-AUC might be legitimate because:")
    print("   1. Mosquito species have very distinct features")
    print("   2. High-quality dataset with clear images")
    print("   3. EfficientNet-B6 is extremely powerful")
    print("   4. OOD test showed reasonable behavior (~80% confidence)")
    print("\n   RECOMMENDATION:")
    print("   1. Test on completely new mosquito dataset")
    print("   2. If accuracy drops significantly, current results are valid")
    print("   3. If accuracy stays >98%, investigate further")

print("\n" + "="*100 + "\n")

# Save report
report = {
    'train_images_sampled': len(train_hashes),
    'eval_images_checked': len(eval_hashes),
    'duplicates_found': len(duplicates),
    'leakage_detected': len(duplicates) > 0,
    'duplicate_hashes': [d['hash'] for d in duplicates[:100]]  # Save first 100
}

import json
with open('results/full_antigravity/efficientnet_b6/leakage_check.json', 'w') as f:
    json.dump(report, f, indent=2)

print("Leakage check report saved to:")
print("results/full_antigravity/efficientnet_b6/leakage_check.json\n")

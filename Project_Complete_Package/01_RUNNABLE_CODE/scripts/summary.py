import os
from pathlib import Path

DATASET_DIR = r"F:\Larva New model\mosquito_base_dataset"

splits = ['train', 'test', 'eval']
train_dir = Path(DATASET_DIR) / 'train'
classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])

print("\n" + "="*80)
print("MOSQUITO DATASET SPLIT SUMMARY")
print("="*80)

for split in splits:
    print(f"\n{split.upper()}:")
    total = 0
    for cls in classes:
        class_dir = Path(DATASET_DIR) / split / cls
        count = len(list(class_dir.glob('*.*')))
        print(f"  {cls:<25} {count:>6} images")
        total += count
    print(f"  {'TOTAL':<25} {total:>6} images")

print("\n" + "="*80)

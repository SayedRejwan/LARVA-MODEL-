import os
import shutil
import random
from pathlib import Path

# =========================
# CONFIG
# =========================
RAW_DIR = r"G:\Downloads\archive (1)"   # <-- your current folder
OUT_DIR = r"F:\Larva New model\mosquito_base_dataset"

TRAIN_RATIO = 0.70
TEST_RATIO  = 0.20
EVAL_RATIO  = 0.10

SEED = 1337
random.seed(SEED)

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif")

# =========================

def make_dir(path):
    os.makedirs(path, exist_ok=True)

def split_class(class_name):
    src_dir = Path(RAW_DIR) / class_name
    images = [p for p in src_dir.iterdir() if p.suffix.lower() in VALID_EXT]

    if len(images) < 10:
        print(f"[WARN] Very small class: {class_name} ({len(images)} images)")

    random.shuffle(images)
    n = len(images)

    n_train = int(n * TRAIN_RATIO)
    n_test  = int(n * TEST_RATIO)

    splits = {
        "train": images[:n_train],
        "test":  images[n_train:n_train + n_test],
        "eval":  images[n_train + n_test:]
    }

    for split, files in splits.items():
        dst = Path(OUT_DIR) / split / class_name
        make_dir(dst)
        for f in files:
            shutil.copy2(f, dst / f.name)
    
    print(f"  ✓ {class_name}: {len(splits['train'])} train, {len(splits['test'])} test, {len(splits['eval'])} eval")

def main():
    classes = sorted([
        d for d in os.listdir(RAW_DIR)
        if (Path(RAW_DIR) / d).is_dir()
    ])

    print("Classes detected:")
    for c in classes:
        print(" -", c)

    print(f"\nOutput directory: {OUT_DIR}")
    print(f"Split ratios: Train={TRAIN_RATIO}, Test={TEST_RATIO}, Eval={EVAL_RATIO}")
    print(f"Random seed: {SEED}\n")

    for cls in classes:
        print(f"Splitting class: {cls}")
        split_class(cls)

    print("\n✅ Base dataset split completed successfully.")
    print("⚠️ OOD dataset was NOT touched.")
    print(f"\n📁 Output location: {OUT_DIR}")

if __name__ == "__main__":
    main()

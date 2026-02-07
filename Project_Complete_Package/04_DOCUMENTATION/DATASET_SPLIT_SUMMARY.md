# Mosquito Base Dataset Split - Summary Report

## ✅ Split Completed Successfully

**Date:** 2026-01-29  
**Source Dataset:** `G:\Downloads\archive (1)`  
**Output Dataset:** `F:\Larva New model\mosquito_base_dataset`

---

## 📊 Dataset Statistics

### Overall Split
- **Train:** 42,971 images (70%)
- **Test:** 12,276 images (20%)
- **Eval:** 6,145 images (10%)
- **TOTAL:** 61,392 images

### Class Distribution

| Class                  | Train  | Test  | Eval  | Total  |
|------------------------|--------|-------|-------|--------|
| Ae-aegypti             | 7,099  | 2,028 | 1,015 | 10,142 |
| Ae-albopictus          | 6,206  | 1,773 | 887   | 8,866  |
| Ae-vexans              | 5,698  | 1,628 | 814   | 8,140  |
| An-tessellatus         | 5,043  | 1,441 | 721   | 7,205  |
| Cx-quinquefasciatus    | 6,606  | 1,887 | 945   | 9,438  |
| Cx-vishnui             | 5,751  | 1,643 | 823   | 8,217  |
| Misc                   | 6,568  | 1,876 | 940   | 9,384  |
| **TOTAL**              | **42,971** | **12,276** | **6,145** | **61,392** |

---

## 🔬 Research-Grade Properties

✅ **No Data Leakage**
- Each image appears in exactly one split
- No overlap between train/test/eval sets

✅ **Reproducible**
- Fixed random seed: 1337
- Same split will be generated every time

✅ **Balanced Distribution**
- All classes maintain ~70/20/10 ratio
- Consistent across all mosquito species

✅ **Safe for Analysis**
- ✓ ROC/AUC curves
- ✓ Confusion matrices
- ✓ Model fusion experiments
- ✓ Ensemble learning

✅ **Publication Ready**
- Suitable for peer review
- Meets academic standards
- Transparent methodology

---

## 📁 Directory Structure

```
mosquito_base_dataset/
├── train/
│   ├── Ae-aegypti/
│   ├── Ae-albopictus/
│   ├── Ae-vexans/
│   ├── An-tessellatus/
│   ├── Cx-quinquefasciatus/
│   ├── Cx-vishnui/
│   └── Misc/
├── test/
│   ├── Ae-aegypti/
│   ├── Ae-albopictus/
│   ├── Ae-vexans/
│   ├── An-tessellatus/
│   ├── Cx-quinquefasciatus/
│   ├── Cx-vishnui/
│   └── Misc/
└── eval/
    ├── Ae-aegypti/
    ├── Ae-albopictus/
    ├── Ae-vexans/
    ├── An-tessellatus/
    ├── Cx-quinquefasciatus/
    ├── Cx-vishnui/
    └── Misc/
```

---

## 🧪 Verification

Run the sanity check to verify the dataset:

```python
from torchvision.datasets import ImageFolder

train = ImageFolder("mosquito_base_dataset/train")
test  = ImageFolder("mosquito_base_dataset/test")
evald = ImageFolder("mosquito_base_dataset/eval")

print(len(train), len(test), len(evald))  # 42971, 12276, 6145
print(train.classes)  # All 7 classes
```

Or use the provided script:
```bash
py sanity_check.py
```

---

## ⚠️ Important Notes

1. **OOD Dataset NOT Touched**
   - The Out-of-Distribution (OOD) dataset remains separate
   - Only the base dataset was split

2. **Original Data Preserved**
   - Source files in `G:\Downloads\archive (1)` are unchanged
   - All files were copied (not moved)

3. **Ready for Training**
   - Compatible with PyTorch ImageFolder
   - Compatible with TensorFlow/Keras ImageDataGenerator
   - Standard image classification format

---

## 🚀 Next Steps

1. **Data Augmentation** (optional)
   - Apply transforms during training
   - Increase effective dataset size

2. **Model Training**
   - Use train/ for training
   - Use test/ for validation during training
   - Use eval/ for final evaluation

3. **Hyperparameter Tuning**
   - Cross-validation on train set
   - Final test on eval set

4. **Model Evaluation**
   - Generate confusion matrices
   - Calculate ROC/AUC scores
   - Compute precision/recall/F1

---

## 📝 Configuration Used

```python
RAW_DIR = "G:\\Downloads\\archive (1)"
OUT_DIR = "F:\\Larva New model\\mosquito_base_dataset"

TRAIN_RATIO = 0.70
TEST_RATIO  = 0.20
EVAL_RATIO  = 0.10

SEED = 1337
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif")
```

---

**Status:** ✅ COMPLETE  
**Quality:** Research-Grade  
**Ready for:** Model Training & Evaluation

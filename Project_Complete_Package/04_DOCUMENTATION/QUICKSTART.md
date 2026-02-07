# Antigravity Quick Start Guide

## 🚀 Getting Started in 5 Minutes

### Step 1: Install Dependencies

```bash
cd "F:\Larva New model"
pip install -r requirements.txt
```

**Key packages:**
- PyTorch (with CUDA support recommended)
- EfficientNet-PyTorch
- Scikit-learn, Matplotlib, OpenCV

### Step 2: Verify Installation

```bash
python test_antigravity.py
```

This will test:
- ✓ All package imports
- ✓ Dataset loading
- ✓ Model creation
- ✓ Fusion model functionality

### Step 3: Run Training (Quick Test)

**Option A: Full Pipeline (Recommended)**
```bash
python -m antigravity.main --individual-epochs 5 --fusion-epochs 3
```

**Option B: Individual Models Only**
```bash
python -m antigravity.main --individual-epochs 10 --skip-fusion
```

**Option C: Evaluation Only (if models trained)**
```bash
python -m antigravity.main --skip-individual --skip-fusion
```

---

## 📊 Understanding the Output

### During Training

You'll see progress bars for:
1. **EfficientNet-B6** training (30 epochs default)
2. **ResNet-18** training (30 epochs default)
3. **Custom CNN** training (30 epochs default)
4. **Fusion head** training (20 epochs default)
5. **End-to-end** fine-tuning (10 epochs default)

### After Training

Results are saved in:

```
F:\Larva New model\
├── checkpoints/
│   ├── individual/
│   │   ├── efficientnet_b6_best.pth
│   │   ├── resnet18_best.pth
│   │   └── custom_cnn_best.pth
│   └── fusion_only/
│       └── fusion_best.pth
└── results/
    ├── efficientnet_b6/
    │   ├── efficientnet_b6_metrics.json
    │   ├── efficientnet_b6_confusion_matrix.png
    │   ├── efficientnet_b6_roc_curves.png
    │   └── efficientnet_b6_confidence_dist.png
    ├── resnet18/
    ├── custom_cnn/
    ├── fusion/
    └── gradcam/
```

---

## 🎯 Common Use Cases

### 1. Train Everything from Scratch

```bash
python -m antigravity.main
```

**Expected time:**
- GPU (RTX 3090): ~4-6 hours
- GPU (RTX 2060): ~8-12 hours
- CPU: Not recommended (days)

### 2. Quick Experiment (Reduced Epochs)

```bash
python -m antigravity.main \
    --individual-epochs 10 \
    --fusion-epochs 5 \
    --end-to-end-epochs 3
```

**Expected time:** ~1-2 hours on GPU

### 3. With OOD Analysis

```bash
python -m antigravity.main \
    --ood-path "path/to/ood/dataset"
```

This adds OOD calibration analysis.

### 4. Resume from Checkpoints

```bash
python -m antigravity.main \
    --skip-individual \
    --skip-fusion
```

Only runs evaluation and visualization.

---

## 📈 Expected Performance

### Individual Models (on Eval Set)

| Model | Accuracy | Parameters |
|-------|----------|------------|
| EfficientNet-B6 | 92-95% | ~43M |
| ResNet-18 | 87-92% | ~11M |
| Custom CNN | 75-85% | ~100K |

### Fusion Model

| Metric | Expected Value |
|--------|---------------|
| Accuracy | 93-97% |
| Improvement | +2-5% over best individual |
| Calibration | Better than individuals |

---

## 🔍 Interpreting Results

### 1. Confusion Matrix

Look for:
- **Diagonal dominance**: Good classification
- **Off-diagonal patterns**: Systematic confusion between classes

### 2. ROC Curves

- **AUC > 0.9**: Excellent
- **AUC 0.8-0.9**: Good
- **AUC < 0.8**: Needs improvement

### 3. Confidence Distribution

**Ideal pattern:**
- Correct predictions: High confidence (>0.8)
- Incorrect predictions: Low confidence (<0.6)

**Bad pattern:**
- Incorrect predictions: High confidence (overconfident)

### 4. OOD Analysis

**Good calibration:**
```
ID confidence:  0.92 ± 0.08
OOD confidence: 0.45 ± 0.15
Calibration score: 0.47 (good!)
```

**Poor calibration:**
```
ID confidence:  0.91 ± 0.09
OOD confidence: 0.88 ± 0.10
Calibration score: 0.03 (overconfident on OOD!)
```

---

## 🛠️ Troubleshooting

### Issue: CUDA Out of Memory

**Solution 1:** Reduce batch size
```bash
python -m antigravity.main --batch-size 16
```

**Solution 2:** Use gradient accumulation (modify train.py)

### Issue: Import Error for efficientnet_pytorch

**Solution:**
```bash
pip install efficientnet-pytorch
```

### Issue: Dataset not found

**Solution:** Check path in `antigravity/dataset.py`:
```python
BASE_DIR = Path(r"F:\Larva New model\mosquito_base_dataset")
```

### Issue: Slow training on CPU

**Solution:** Install PyTorch with CUDA:
```bash
# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## 📊 Monitoring Training

### Real-time Metrics

During training, you'll see:
```
Epoch 15/30
----------------------------------------
Training efficientnet_b6: 100%|████| 1343/1343 [05:23<00:00]
  loss: 0.1234, acc: 95.67%

Validating efficientnet_b6: 100%|████| 384/384 [01:12<00:00]

Epoch 15 Summary:
  Train Loss: 0.1234 | Train Acc: 95.67%
  Val Loss:   0.1567 | Val Acc:   94.23%
  ✓ Saved best model (acc: 94.23%)
```

### Key Indicators

- **Loss decreasing**: Model is learning
- **Val acc > Train acc**: Good generalization
- **Val acc < Train acc**: Some overfitting (normal)
- **Val acc plateauing**: Consider early stopping

---

## 🎓 Next Steps

### 1. Analyze Results

```bash
# View metrics
cat results/fusion/fusion_metrics.json

# Open visualizations
start results/fusion/fusion_confusion_matrix.png
start results/fusion/fusion_roc_curves.png
```

### 2. Compare Models

Check the comparison table printed at the end:
```
MODEL COMPARISON SUMMARY
================================================================================
Model                Accuracy     Precision    Recall       F1           ROC-AUC     
--------------------------------------------------------------------------------
efficientnet_b6      94.23        0.9421       0.9423       0.9422       0.9856      
resnet18             91.45        0.9142       0.9145       0.9143       0.9734      
custom_cnn           82.67        0.8265       0.8267       0.8266       0.9234      
fusion               96.12        0.9610       0.9612       0.9611       0.9912      
================================================================================
```

### 3. Experiment

Try different configurations:
- Improved Custom CNN: `custom_cnn_improved=True` in fusion.py
- Different fusion architectures
- Data augmentation strategies
- Learning rate schedules

---

## 📧 Need Help?

1. Check the full README: `antigravity/README.md`
2. Review module documentation in each .py file
3. Run test script: `python test_antigravity.py`

---

**Happy Training! 🚀**

# How to Run the Antigravity System

## Quick Start (Recommended)

### Step 1: Install Dependencies

```bash
cd "f:\Larva New model\Project_Complete_Package\01_RUNNABLE_CODE"
pip install -r requirements.txt
```

**Required packages**:
- torch >= 1.10
- torchvision >= 0.11
- efficientnet-pytorch
- scikit-learn
- matplotlib
- seaborn
- opencv-python
- tqdm
- numpy
- pillow

---

### Step 2: Verify Installation

```bash
cd scripts
python test_antigravity.py
```

**Expected output**:
```
================================================================================
ANTIGRAVITY SYSTEM TEST
================================================================================

✅ All imports successful
✅ Dataset module ready
✅ CNN module ready
✅ Fusion module ready
✅ Training module ready
✅ Evaluation module ready
✅ OOD module ready
✅ GradCAM module ready

System is ready to use!
```

---

### Step 3: Run Training

#### Option A: Full Training (Recommended)
```bash
python run_complete_training.py
```

**What this does**:
1. Trains EfficientNet-B6 (30 epochs)
2. Trains ResNet-18 (30 epochs)
3. Trains Custom CNN (30 epochs)
4. Trains Fusion head (20 epochs)
5. Fine-tunes entire system (10 epochs)
6. Evaluates all models
7. Generates visualizations

**Time**: ~5-6 hours on RTX 3090

#### Option B: Quick Test (Fast)
```bash
python run_complete_training.py --individual-epochs 5 --fusion-epochs 3 --end-to-end-epochs 2
```

**Time**: ~30 minutes on RTX 3090

---

### Step 4: View Results

```bash
python view_results.py
```

**Output location**: `../02_OUTPUTS/results/`

**Generated files**:
- Confusion matrices
- ROC curves
- Confidence distributions
- Per-class metrics
- JSON metrics files

---

## Advanced Usage

### Train Individual Models Only

```bash
python train_full_antigravity.py --skip-fusion
```

### Evaluate Existing Checkpoints

```bash
python evaluate_checkpoint.py --checkpoint ../02_OUTPUTS/checkpoints/full_antigravity/efficientnet_b6_best.pth
```

### Run OOD Analysis

```bash
python test_ood_farm_insects.py --ood-path "path/to/ood/dataset"
```

---

## Using the Python Package

### Import the Package

```python
import sys
sys.path.append('f:/Larva New model/Project_Complete_Package/01_RUNNABLE_CODE')

from antigravity import create_fusion_model, get_dataloaders
```

### Load Data

```python
loaders = get_dataloaders(batch_size=32)

train_loader = loaders['train']
test_loader = loaders['test']
eval_loader = loaders['eval']
```

### Create Model

```python
model = create_fusion_model(num_classes=7)
print(f"Total parameters: {model.get_num_params():,}")
```

### Train Model

```python
from antigravity.train import train_individual_models, train_fusion_head, train_end_to_end

# Phase 1: Train individual models
train_individual_models(model, loaders, epochs=30)

# Phase 2: Train fusion head
train_fusion_head(model, loaders, epochs=20)

# Phase 3: End-to-end fine-tuning
train_end_to_end(model, loaders, epochs=10)
```

### Evaluate Model

```python
from antigravity.evaluate import evaluate_model

metrics = evaluate_model(model, test_loader, class_names)
print(f"Accuracy: {metrics['accuracy']:.2%}")
```

---

## Directory Structure After Running

```
Project_Complete_Package/
├── 01_RUNNABLE_CODE/
│   └── (code files)
│
├── 02_OUTPUTS/
│   ├── checkpoints/
│   │   ├── individual/
│   │   │   ├── efficientnet_b6_best.pth
│   │   │   ├── resnet18_best.pth
│   │   │   └── custom_cnn_best.pth
│   │   └── full_antigravity/
│   │       └── fusion_best.pth
│   │
│   └── results/
│       └── full_antigravity/
│           ├── efficientnet_b6/
│           │   ├── efficientnet_b6_metrics.json
│           │   ├── efficientnet_b6_confusion_matrix.png
│           │   ├── efficientnet_b6_roc_curves.png
│           │   └── ...
│           ├── resnet18/
│           ├── custom_cnn/
│           └── fusion/
│
├── 03_DATA/
│   └── mosquito_base_dataset/
│
├── 04_DOCUMENTATION/
│   └── (documentation files)
│
└── 05_QUICK_START/
    └── (quick start files)
```

---

## Troubleshooting

### Issue: CUDA out of memory

**Solution**: Reduce batch size
```bash
python run_complete_training.py --batch-size 16
```

### Issue: Import errors

**Solution**: Ensure you're in the correct directory
```bash
cd "f:\Larva New model\Project_Complete_Package\01_RUNNABLE_CODE"
python -c "import antigravity; print('Success!')"
```

### Issue: Dataset not found

**Solution**: Update dataset path in `antigravity/dataset.py`
```python
BASE_DIR = Path(r"f:\Larva New model\Project_Complete_Package\03_DATA\mosquito_base_dataset")
```

---

## Command-Line Arguments

### run_complete_training.py

```bash
python run_complete_training.py \
    --batch-size 32 \
    --individual-epochs 30 \
    --fusion-epochs 20 \
    --end-to-end-epochs 10 \
    --learning-rate 1e-4 \
    --device cuda
```

**Arguments**:
- `--batch-size`: Batch size (default: 32)
- `--individual-epochs`: Epochs for Phase 1 (default: 30)
- `--fusion-epochs`: Epochs for Phase 2 (default: 20)
- `--end-to-end-epochs`: Epochs for Phase 3 (default: 10)
- `--learning-rate`: Initial learning rate (default: 1e-4)
- `--device`: Device to use (default: cuda)
- `--skip-individual`: Skip Phase 1
- `--skip-fusion`: Skip Phase 2
- `--skip-eval`: Skip evaluation

---

## Expected Training Output

```
================================================================================
PHASE 1: TRAINING INDIVIDUAL MODELS
================================================================================

Training EfficientNet-B6...
Epoch 1/30: Loss=1.234, Val Acc=45.2%
Epoch 2/30: Loss=0.987, Val Acc=67.8%
...
Epoch 30/30: Loss=0.123, Val Acc=94.2%
✅ Best validation accuracy: 94.2%

Training ResNet-18...
Epoch 1/30: Loss=1.456, Val Acc=42.1%
...
Epoch 30/30: Loss=0.234, Val Acc=89.7%
✅ Best validation accuracy: 89.7%

Training Custom CNN...
Epoch 1/30: Loss=1.789, Val Acc=35.6%
...
Epoch 30/30: Loss=0.456, Val Acc=78.3%
✅ Best validation accuracy: 78.3%

================================================================================
PHASE 2: TRAINING FUSION HEAD
================================================================================

Epoch 1/20: Loss=0.345, Val Acc=95.1%
...
Epoch 20/20: Loss=0.089, Val Acc=96.5%
✅ Best validation accuracy: 96.5%

================================================================================
PHASE 3: END-TO-END FINE-TUNING
================================================================================

Epoch 1/10: Loss=0.078, Val Acc=96.6%
...
Epoch 10/10: Loss=0.045, Val Acc=96.8%
✅ Best validation accuracy: 96.8%

================================================================================
FINAL EVALUATION
================================================================================

Test Accuracy: 96.8%
Precision: 0.968
Recall: 0.968
F1-Score: 0.968
ROC-AUC: 0.995

✅ Training complete!
```

---

## Next Steps

1. **View results**: Check `02_OUTPUTS/results/`
2. **Read documentation**: See `04_DOCUMENTATION/`
3. **Experiment**: Modify hyperparameters and retrain
4. **Deploy**: Use trained models for inference

---

## Support

For detailed documentation, see:
- [PROJECT_PROPOSAL.md](../04_DOCUMENTATION/PROJECT_PROPOSAL.md)
- [FULL_METHODOLOGY.md](../04_DOCUMENTATION/FULL_METHODOLOGY.md)
- [TECHNICAL_DEEP_DIVE.md](../04_DOCUMENTATION/TECHNICAL_DEEP_DIVE.md)
- [PARAMETER_MAPPINGS.md](../04_DOCUMENTATION/PARAMETER_MAPPINGS.md)

---

**Ready to run! 🚀**

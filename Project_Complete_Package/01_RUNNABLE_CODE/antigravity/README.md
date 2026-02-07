# Antigravity Fusion System 🚀

**Research-Grade Mosquito Classification with Multi-Model Fusion**

A sophisticated deep learning system that combines three models with different inductive biases to study agreement/disagreement patterns, detect overconfidence, and analyze out-of-distribution (OOD) collapse.

---

## 🎯 Overview

Antigravity implements **late fusion** architecture combining:

1. **EfficientNet-B6** - Pretrained on ImageNet (compound scaling)
2. **ResNet-18** - Pretrained on ImageNet (residual connections)
3. **Custom CNN** - Trained from scratch (simple architecture)

### Why This Matters

- **Inductive Bias Fusion**: Combines pretrained knowledge + from-scratch learning
- **Agreement Analysis**: Studies when models agree/disagree
- **Overconfidence Detection**: Identifies when models are incorrectly confident
- **OOD Robustness**: Analyzes behavior on out-of-distribution data

---

## 🏗️ Architecture

```
Input Image (224×224×3)
    ├─ EfficientNet-B6 → logits (7)
    ├─ ResNet-18       → logits (7)
    └─ Custom CNN      → logits (7)
            ↓
    Concatenate → 21-dim vector
            ↓
    Fusion Head (MLP)
      [21 → 256 → 128 → 7]
            ↓
    Final Softmax
```

### Late Fusion Benefits

✅ Preserves individual model behavior  
✅ Enables per-model ROC analysis  
✅ Studies model agreement patterns  
✅ Detects overconfidence systematically  

---

## 📁 Project Structure

```
antigravity/
├── dataset.py      # Data loading and augmentation
├── cnn.py          # Custom CNN architectures
├── fusion.py       # Fusion model implementation
├── train.py        # Training loops and optimizers
├── evaluate.py     # Comprehensive evaluation metrics
├── ood.py          # OOD analysis and calibration
├── gradcam.py      # Visual explanations (Grad-CAM)
└── main.py         # Complete pipeline orchestration
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Dataset

Ensure your dataset is split into `train/`, `test/`, and `eval/` directories:

```
mosquito_base_dataset/
├── train/
│   ├── Ae-aegypti/
│   ├── Ae-albopictus/
│   └── ...
├── test/
│   └── ...
└── eval/
    └── ...
```

### 3. Run Complete Pipeline

```bash
cd "F:\Larva New model"
python -m antigravity.main --individual-epochs 30 --fusion-epochs 20
```

### 4. Run with OOD Analysis

```bash
python -m antigravity.main --ood-path "path/to/ood/dataset"
```

---

## 📊 Evaluation Protocol

### 1️⃣ Individual Model Performance

Each model is evaluated separately:
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC (one-vs-rest)
- Confusion Matrix
- Confidence Statistics

### 2️⃣ Fusion Performance

The fusion model is evaluated on:
- Overall accuracy improvement
- Confidence variance reduction
- Agreement with individual models

### 3️⃣ OOD Collapse Test

Critical metrics for OOD robustness:

```python
# Max softmax confidence
confidence = torch.softmax(logits, dim=1).max(dim=1)[0]

# Compare:
# - ID confidence (should be high)
# - OOD confidence (should be low)

# Overconfidence = failure mode
# Low OOD confidence + correct ROC = robustness
```

**Interpretation:**
- ✅ **Good**: ID confidence > OOD confidence (calibrated)
- ⚠️ **Moderate**: Small difference (some calibration)
- ❌ **Poor**: OOD confidence high (overconfident)

---

## 🔬 Research Features

### Agreement Analysis

```python
fusion_model.get_agreement_score(images)
# Returns:
# - effnet_resnet: Pairwise agreement
# - effnet_cnn: Pairwise agreement
# - resnet_cnn: Pairwise agreement
# - all_three: All models agree
# - fusion_majority: Fusion agrees with majority
```

### Individual Predictions

```python
predictions = fusion_model.get_individual_predictions(images)
# Returns dict with logits, probs, preds, confidence for each model
```

### OOD Metrics

```python
analyzer = OODAnalyzer(model, device, class_names)
comparison = analyzer.compare_id_ood(id_loader, ood_loader)

# Key metrics:
# - confidence_diff: ID - OOD confidence
# - entropy_diff: OOD - ID entropy
# - overconfidence_score: OOD confidence
# - calibration_score: ID - OOD confidence
```

---

## 📈 Expected Results

### Individual Models

| Model | Expected Accuracy | Parameters |
|-------|------------------|------------|
| EfficientNet-B6 | 90-95% | ~43M |
| ResNet-18 | 85-90% | ~11M |
| Custom CNN | 70-80% | ~100K |

### Fusion Model

- **Accuracy**: 92-97% (typically 2-5% improvement)
- **Calibration**: Better uncertainty estimates
- **Robustness**: Lower OOD confidence

---

## 🎨 Visualizations

### Generated Outputs

1. **Confusion Matrices** (normalized & raw)
2. **ROC Curves** (per-class, one-vs-rest)
3. **Confidence Distributions** (correct vs incorrect)
4. **OOD Comparisons** (ID vs OOD confidence)
5. **GradCAM Heatmaps** (visual explanations)
6. **Entropy Analysis** (uncertainty visualization)

All saved in `results/` directory.

---

## 🛠️ Advanced Usage

### Train Individual Models Only

```bash
python -m antigravity.main --skip-fusion --skip-eval
```

### Evaluate Pre-trained Models

```bash
python -m antigravity.main --skip-individual --skip-fusion
```

### Custom Training Parameters

```bash
python -m antigravity.main \
    --batch-size 64 \
    --individual-epochs 50 \
    --fusion-epochs 30 \
    --end-to-end-epochs 15
```

### Skip Specific Phases

```bash
python -m antigravity.main \
    --skip-individual \  # Use existing checkpoints
    --skip-viz           # Skip GradCAM generation
```

---

## 📝 Configuration

Edit `antigravity/dataset.py` to customize:

```python
class DatasetConfig:
    BASE_DIR = Path(r"F:\Larva New model\mosquito_base_dataset")
    IMG_SIZE = 224
    BATCH_SIZE = 32
    NUM_WORKERS = 4
```

---

## 🔍 Key Metrics Explained

### Calibration Score

```
calibration_score = ID_confidence - OOD_confidence
```

- **> 0.1**: Well calibrated (good)
- **0 to 0.1**: Moderately calibrated
- **< 0**: Poorly calibrated (overconfident on OOD)

### Overconfidence Score

```
overconfidence_score = OOD_confidence
```

- **< 0.6**: Low overconfidence (good)
- **0.6-0.8**: Moderate overconfidence
- **> 0.8**: High overconfidence (bad)

### Agreement Metrics

- **all_three**: Proportion where all 3 models agree
- **fusion_majority**: How often fusion follows majority vote

High agreement on correct predictions = good ensemble diversity

---

## 📦 Output Structure

```
results/
├── efficientnet_b6/
│   ├── metrics.json
│   ├── confusion_matrix.png
│   ├── roc_curves.png
│   └── confidence_dist.png
├── resnet18/
│   └── ...
├── custom_cnn/
│   └── ...
├── fusion/
│   └── ...
├── ood/
│   ├── efficientnet_b6/
│   ├── resnet18/
│   ├── custom_cnn/
│   └── fusion/
└── gradcam/
    ├── efficientnet/
    ├── resnet/
    └── custom_cnn/

checkpoints/
├── individual/
│   ├── efficientnet_b6_best.pth
│   ├── resnet18_best.pth
│   └── custom_cnn_best.pth
├── fusion_only/
│   └── fusion_best.pth
└── end_to_end/
    └── fusion_best.pth
```

---

## 🧪 Research Questions Answered

1. **Does fusion improve over individual models?**
   - Compare accuracy metrics across all models

2. **Which model is most confident?**
   - Analyze confidence distributions

3. **Do models agree on difficult samples?**
   - Check agreement scores on low-confidence predictions

4. **Are models overconfident on OOD data?**
   - Compare ID vs OOD confidence

5. **Which regions do models focus on?**
   - Analyze GradCAM visualizations

---

## 🎓 Citation

If you use this system in your research, please cite:

```bibtex
@software{antigravity2026,
  title={Antigravity: Multi-Model Fusion for Robust Classification},
  author={Antigravity Research Team},
  year={2026},
  url={https://github.com/yourusername/antigravity}
}
```

---

## 📄 License

MIT License - See LICENSE file for details

---

## 🤝 Contributing

Contributions welcome! Please open an issue or submit a pull request.

---

## 📧 Contact

For questions or collaboration: [your-email@example.com]

---

**Built with ❤️ for robust and interpretable deep learning**

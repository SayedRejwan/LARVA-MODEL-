# 🚀 Antigravity Fusion System

**Research-Grade Mosquito Classification with Multi-Model Bias Fusion**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Documentation](#documentation)
- [Results](#results)
- [Project Structure](#project-structure)
- [Citation](#citation)

---

## 🎯 Overview

**Antigravity** is a sophisticated deep learning system that combines three models with different inductive biases to achieve robust mosquito classification. The system implements **late fusion** architecture to:

- ✅ Combine pretrained and from-scratch models
- ✅ Study model agreement/disagreement patterns
- ✅ Detect overconfidence systematically
- ✅ Analyze out-of-distribution (OOD) behavior

### Key Innovation

Instead of relying on a single model, Antigravity fuses:
1. **EfficientNet-B6** (pretrained, compound scaling)
2. **ResNet-18** (pretrained, residual connections)
3. **Custom CNN** (from scratch, simple architecture)

This diversity enables robust predictions and uncertainty quantification.

---

## 🏗️ Architecture

![Architecture Diagram](antigravity_architecture.png)

### Late Fusion Pipeline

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

**Why Late Fusion?**
- Preserves individual model behavior
- Enables per-model ROC analysis
- Studies agreement patterns
- Detects overconfidence

---

## ✨ Features

### 🎯 Core Capabilities

- **Multi-Model Training**: Train EfficientNet-B6, ResNet-18, and Custom CNN
- **Fusion Learning**: Two-stage fusion (head-only + end-to-end)
- **Comprehensive Evaluation**: Accuracy, ROC-AUC, F1, Confusion Matrices
- **OOD Analysis**: Detect overconfidence on out-of-distribution data
- **Visual Explanations**: GradCAM heatmaps for interpretability

### 🔬 Research Features

- **Agreement Analysis**: Study when models agree/disagree
- **Confidence Calibration**: Compare ID vs OOD confidence
- **Bias Fusion**: Combine different inductive biases
- **Uncertainty Quantification**: Entropy and confidence analysis

---

## 📦 Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- 16GB+ RAM

### Step 1: Clone/Download

```bash
cd "F:\Larva New model"
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

**Key packages:**
- `torch>=2.0.0`
- `torchvision>=0.15.0`
- `efficientnet-pytorch>=0.7.1`
- `scikit-learn>=1.2.0`
- `matplotlib>=3.7.0`
- `opencv-python>=4.7.0`

### Step 3: Verify Installation

```bash
python test_antigravity.py
```

---

## 🚀 Quick Start

### 1. Full Training Pipeline

```bash
python -m antigravity.main
```

**Expected time:** ~5 hours on RTX 3090

### 2. Quick Test (Reduced Epochs)

```bash
python -m antigravity.main --individual-epochs 5 --fusion-epochs 3
```

**Expected time:** ~30 minutes on RTX 3090

### 3. With OOD Analysis

```bash
python -m antigravity.main --ood-path "path/to/ood/dataset"
```

### 4. Custom Configuration

```bash
python -m antigravity.main \
    --batch-size 64 \
    --individual-epochs 50 \
    --fusion-epochs 30 \
    --end-to-end-epochs 15
```

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [QUICKSTART.md](QUICKSTART.md) | 5-minute getting started guide |
| [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) | Complete feature overview |
| [antigravity/README.md](antigravity/README.md) | Detailed technical documentation |
| [DATASET_SPLIT_SUMMARY.md](DATASET_SPLIT_SUMMARY.md) | Dataset information |

---

## 📊 Results

### Dataset

- **Total Images:** 61,392
- **Classes:** 7 mosquito species
- **Split:** 70% train / 20% test / 10% eval

| Class | Train | Test | Eval | Total |
|-------|-------|------|------|-------|
| Ae-aegypti | 7,099 | 2,028 | 1,015 | 10,142 |
| Ae-albopictus | 6,206 | 1,773 | 887 | 8,866 |
| Ae-vexans | 5,698 | 1,628 | 814 | 8,140 |
| An-tessellatus | 5,043 | 1,441 | 721 | 7,205 |
| Cx-quinquefasciatus | 6,606 | 1,887 | 945 | 9,438 |
| Cx-vishnui | 5,751 | 1,643 | 823 | 8,217 |
| Misc | 6,568 | 1,876 | 940 | 9,384 |

### Expected Performance

| Model | Accuracy | Parameters |
|-------|----------|------------|
| EfficientNet-B6 | 92-95% | ~43M |
| ResNet-18 | 87-92% | ~11M |
| Custom CNN | 75-85% | ~100K |
| **Fusion** | **93-97%** | **~54M** |

**Fusion Improvement:** +2-5% over best individual model

---

## 📁 Project Structure

```
F:\Larva New model\
│
├── antigravity/                    # Main package
│   ├── __init__.py                # Package initialization
│   ├── dataset.py                 # Data loading & augmentation
│   ├── cnn.py                     # Custom CNN architectures
│   ├── fusion.py                  # Late fusion model
│   ├── train.py                   # Training loops
│   ├── evaluate.py                # Evaluation metrics
│   ├── ood.py                     # OOD analysis
│   ├── gradcam.py                 # Visual explanations
│   ├── main.py                    # Complete pipeline
│   └── README.md                  # Technical docs
│
├── mosquito_base_dataset/         # Dataset (70/20/10 split)
│   ├── train/                     # 42,971 images
│   ├── test/                      # 12,276 images
│   └── eval/                      # 6,145 images
│
├── checkpoints/                   # Model weights (created during training)
├── results/                       # Metrics & visualizations (created during eval)
│
├── requirements.txt               # Dependencies
├── test_antigravity.py           # System verification
├── generate_diagrams.py          # Architecture visualizations
│
├── README.md                      # This file
├── QUICKSTART.md                 # Quick start guide
├── IMPLEMENTATION_SUMMARY.md     # Feature overview
└── DATASET_SPLIT_SUMMARY.md      # Dataset info
```

---

## 🎓 Research Applications

### 1. Bias Fusion Study

Investigate how different inductive biases complement each other:
- Pretrained knowledge (ImageNet)
- Architecture differences (EfficientNet vs ResNet)
- From-scratch learning (Custom CNN)

### 2. Overconfidence Detection

Systematically analyze when models are confident but wrong:
```python
from antigravity import OODAnalyzer

analyzer = OODAnalyzer(model, device, class_names)
comparison = analyzer.compare_id_ood(id_loader, ood_loader)

print(f"Calibration score: {comparison['calibration_score']:.3f}")
# Good: > 0.1 (model less confident on OOD)
# Bad: < 0 (model overconfident on OOD)
```

### 3. Agreement Analysis

Study model consensus patterns:
```python
agreement = fusion_model.get_agreement_score(images)

print(f"All three agree: {agreement['all_three']:.2%}")
print(f"Fusion follows majority: {agreement['fusion_majority']:.2%}")
```

---

## 🔍 Key Metrics

### Calibration Score

```
calibration_score = ID_confidence - OOD_confidence
```

- **> 0.1**: Well calibrated ✅
- **0 to 0.1**: Moderately calibrated ⚠️
- **< 0**: Overconfident on OOD ❌

### Overconfidence Score

```
overconfidence_score = OOD_confidence
```

- **< 0.6**: Low overconfidence ✅
- **0.6-0.8**: Moderate overconfidence ⚠️
- **> 0.8**: High overconfidence ❌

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

### Skip Specific Phases

```bash
python -m antigravity.main \
    --skip-individual \  # Use existing checkpoints
    --skip-viz           # Skip GradCAM generation
```

---

## 📈 Workflow

![Workflow Diagram](antigravity_workflow.png)

1. **Data Preparation**: Load and augment dataset
2. **Individual Training**: Train three models separately
3. **Fusion Training**: Combine models with fusion head
4. **Evaluation**: Comprehensive metrics and analysis
5. **OOD Analysis**: Test robustness and calibration

---

## 🎨 Visualizations

The system generates:

- ✅ Confusion matrices (raw & normalized)
- ✅ ROC curves (per-class, one-vs-rest)
- ✅ Confidence distributions
- ✅ OOD comparison plots
- ✅ GradCAM heatmaps
- ✅ Entropy analysis

All saved in `results/` directory.

---

## 🤝 Contributing

Contributions welcome! Areas of interest:

- Additional fusion architectures
- New OOD detection methods
- Improved calibration techniques
- Alternative visualization methods

---

## 📄 License

MIT License - See LICENSE file for details

---

## 📧 Citation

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

## 🙏 Acknowledgments

- EfficientNet: [Tan & Le, 2019](https://arxiv.org/abs/1905.11946)
- ResNet: [He et al., 2015](https://arxiv.org/abs/1512.03385)
- GradCAM: [Selvaraju et al., 2017](https://arxiv.org/abs/1610.02391)

---

## 📞 Support

- **Documentation**: See docs in `antigravity/` and markdown files
- **Issues**: Open an issue on GitHub
- **Questions**: Contact [your-email@example.com]

---

<div align="center">

**Built with ❤️ for robust and interpretable deep learning**

[Documentation](antigravity/README.md) • [Quick Start](QUICKSTART.md) • [Examples](IMPLEMENTATION_SUMMARY.md)

</div>

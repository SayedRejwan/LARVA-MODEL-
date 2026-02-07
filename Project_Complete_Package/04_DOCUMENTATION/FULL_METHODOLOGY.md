# Full Methodology: Antigravity Multi-Model Fusion System

## Table of Contents
1. [Research Design](#1-research-design)
2. [Data Collection & Preparation](#2-data-collection--preparation)
3. [Model Architecture Design](#3-model-architecture-design)
4. [Training Methodology](#4-training-methodology)
5. [Evaluation Methodology](#5-evaluation-methodology)
6. [Statistical Analysis](#6-statistical-analysis)

---

## 1. Research Design

### 1.1 Research Questions

**RQ1**: Does multi-model fusion improve classification accuracy over individual models?

**RQ2**: How do models with different inductive biases agree/disagree on predictions?

**RQ3**: Are deep learning models overconfident on out-of-distribution data?

**RQ4**: Can late fusion preserve interpretability while improving performance?

### 1.2 Experimental Design

**Type**: Comparative experimental study

**Independent Variables**:
- Model architecture (EfficientNet-B6, ResNet-18, Custom CNN)
- Training strategy (pretrained vs from-scratch)
- Fusion approach (late fusion with MLP)

**Dependent Variables**:
- Classification accuracy
- Confidence calibration
- Agreement scores
- OOD robustness

**Controls**:
- Fixed random seeds (reproducibility)
- Identical data splits across all models
- Consistent hyperparameters where applicable
- Same evaluation protocol

---

## 2. Data Collection & Preparation

### 2.1 Dataset Description

**Source**: Mosquito larva image dataset  
**Total Images**: 61,392 images  
**Classes**: 7 mosquito species
- Ae-aegypti
- Ae-albopictus
- An-arabiensis
- An-gambiae
- An-stephensi
- Cx-pipiens
- Cx-quinquefasciatus

### 2.2 Data Splitting Strategy

**Rationale**: Stratified random split to ensure class balance

**Split Ratios**:
- **Training**: 70% (42,971 images)
  - Purpose: Model learning
  - Augmentation: Applied
  
- **Testing**: 20% (12,276 images)
  - Purpose: Final evaluation
  - Augmentation: None
  
- **Validation**: 10% (6,145 images)
  - Purpose: Hyperparameter tuning, early stopping
  - Augmentation: None

**Implementation**:
```python
# Stratified split maintaining class distribution
train_ratio = 0.70
test_ratio = 0.20
eval_ratio = 0.10

# Per-class splitting to ensure balance
for each_class:
    shuffle(images)
    split_by_ratio(train, test, eval)
```

### 2.3 Data Preprocessing

**Image Standardization**:
- Resize: 224×224 pixels (standard for ImageNet-pretrained models)
- Normalization: ImageNet mean/std
  - Mean: [0.485, 0.456, 0.406]
  - Std: [0.229, 0.224, 0.225]

**Rationale**: Pretrained models expect ImageNet preprocessing

### 2.4 Data Augmentation

**Training Augmentation** (applied online during training):

1. **Random Horizontal Flip** (p=0.5)
   - Rationale: Mosquito orientation is arbitrary
   
2. **Random Rotation** (±15°)
   - Rationale: Larvae can be photographed at any angle
   
3. **Color Jitter**
   - Brightness: ±20%
   - Contrast: ±20%
   - Saturation: ±20%
   - Rationale: Varying lighting conditions in field

**Validation/Test**: No augmentation (evaluate on clean data)

### 2.5 Data Quality Assurance

**Checks Performed**:
- ✅ No duplicate images across splits
- ✅ Class distribution maintained in all splits
- ✅ No corrupted images
- ✅ Consistent image formats
- ✅ No data leakage between splits

---

## 3. Model Architecture Design

### 3.1 Architecture Selection Rationale

**Goal**: Combine models with **different inductive biases**

#### Model 1: EfficientNet-B6
**Selection Rationale**:
- State-of-the-art accuracy on ImageNet
- Compound scaling (depth, width, resolution)
- Efficient parameter usage
- Strong transfer learning performance

**Architecture**:
- Pretrained on ImageNet
- Modified final layer: 1000 → 7 classes
- Parameters: ~43M

#### Model 2: ResNet-18
**Selection Rationale**:
- Different architecture family (residual connections)
- Proven robustness
- Lighter than EfficientNet (faster inference)
- Different feature extraction strategy

**Architecture**:
- Pretrained on ImageNet
- Modified final layer: 1000 → 7 classes
- Parameters: ~11M

#### Model 3: Custom CNN
**Selection Rationale**:
- **Intentionally simple** to provide different bias
- Trained from scratch (no ImageNet bias)
- Acts as regularizer in fusion
- Helps detect pretrained model overconfidence

**Architecture**:
```
Input (224×224×3)
  ↓
Conv2D(3→32) + BN + ReLU + MaxPool
  ↓
Conv2D(32→64) + BN + ReLU + MaxPool
  ↓
Conv2D(64→128) + BN + ReLU + AdaptiveAvgPool
  ↓
Linear(128→7)
```
- Parameters: ~100K

### 3.2 Fusion Architecture Design

**Approach**: Late Fusion (decision-level fusion)

**Rationale**:
- Preserves individual model outputs (interpretability)
- Enables per-model analysis
- Allows studying agreement patterns
- Flexible fusion strategy learning

**Architecture**:
```
EfficientNet-B6 → logits (7)
ResNet-18       → logits (7)  ──→ Concatenate (21) → MLP → Final logits (7)
Custom CNN      → logits (7)
```

**Fusion Head (MLP)**:
```
Linear(21 → 256) + ReLU + Dropout(0.5)
  ↓
Linear(256 → 128) + ReLU + Dropout(0.3)
  ↓
Linear(128 → 7)
```

**Design Decisions**:
- **Why logits, not probabilities?**: Preserves gradient flow, more information
- **Why MLP?**: Learns optimal combination weights
- **Why dropout?**: Prevents overfitting to specific model outputs

---

## 4. Training Methodology

### 4.1 Three-Phase Training Strategy

#### Phase 1: Individual Model Training (30 epochs each)

**Objective**: Train each model to convergence independently

**Configuration**:
- Optimizer: Adam
- Learning rate: 1e-4 (EfficientNet, ResNet), 1e-3 (Custom CNN)
- Batch size: 32
- Loss: CrossEntropyLoss
- Scheduler: ReduceLROnPlateau (patience=5, factor=0.5)

**Rationale**:
- Each model learns its own feature representations
- No fusion bias at this stage
- Establishes baseline performance

**Checkpointing**:
- Save best model based on validation accuracy
- Early stopping if no improvement for 10 epochs

#### Phase 2: Fusion Head Training (20 epochs)

**Objective**: Learn optimal combination of individual models

**Configuration**:
- **Freeze**: All three backbone models
- **Train**: Only fusion MLP
- Optimizer: Adam
- Learning rate: 1e-3
- Batch size: 32

**Rationale**:
- Prevents catastrophic forgetting of individual models
- Fusion learns to combine existing features
- Faster training (fewer parameters)

**Process**:
1. Load best checkpoints from Phase 1
2. Freeze all backbone parameters
3. Initialize fusion head randomly
4. Train fusion head only

#### Phase 3: End-to-End Fine-tuning (10 epochs)

**Objective**: Jointly optimize entire system

**Configuration**:
- **Unfreeze**: All models
- Optimizer: Adam
- Learning rate: 1e-5 (low to preserve learned features)
- Batch size: 32

**Rationale**:
- Allows backbones to adapt to fusion
- Fine-tunes feature extraction for optimal fusion
- Low LR prevents catastrophic forgetting

### 4.2 Hyperparameter Selection

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| Batch size | 32 | Balance between memory and gradient stability |
| Initial LR (pretrained) | 1e-4 | Standard for fine-tuning |
| Initial LR (from-scratch) | 1e-3 | Higher for random initialization |
| Weight decay | 1e-4 | L2 regularization |
| Dropout (fusion) | 0.5, 0.3 | Prevent overfitting |
| Scheduler patience | 5 | Allow plateaus before reducing LR |

### 4.3 Training Monitoring

**Metrics Tracked**:
- Training loss (per epoch)
- Validation loss (per epoch)
- Validation accuracy (per epoch)
- Learning rate (per epoch)

**Early Stopping**:
- Patience: 10 epochs
- Metric: Validation accuracy
- Mode: Maximize

---

## 5. Evaluation Methodology

### 5.1 Performance Metrics

#### Classification Metrics

**Accuracy**:
```
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```
- Overall correctness
- Macro-averaged across classes

**Precision** (per-class and macro):
```
Precision = TP / (TP + FP)
```
- How many predicted positives are correct

**Recall** (per-class and macro):
```
Recall = TP / (TP + FN)
```
- How many actual positives are found

**F1-Score** (per-class and macro):
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
- Harmonic mean of precision and recall

**ROC-AUC** (one-vs-rest, per-class):
- Area under ROC curve
- Measures discrimination ability
- Computed for each class separately

#### Confidence Metrics

**Mean Confidence**:
```
Confidence = max(softmax(logits))
```
- Average confidence on correct predictions
- Average confidence on incorrect predictions

**Calibration Score** (for OOD):
```
Calibration = mean(ID_confidence) - mean(OOD_confidence)
```
- Positive = well-calibrated
- Negative = overconfident on OOD

**Entropy**:
```
Entropy = -Σ p_i × log(p_i)
```
- Measures prediction uncertainty
- Lower = more confident

#### Agreement Metrics

**Pairwise Agreement**:
```
Agreement(A, B) = mean(pred_A == pred_B)
```
- Computed for all model pairs

**Three-way Agreement**:
```
All_agree = mean((pred_A == pred_B) & (pred_B == pred_C))
```

**Fusion-Majority Agreement**:
```
Majority = mode(pred_A, pred_B, pred_C)
Fusion_majority = mean(pred_fusion == majority)
```

### 5.2 Evaluation Protocol

**Test Set Evaluation**:
1. Load best checkpoint from Phase 3
2. Set model to eval mode (disable dropout, batchnorm)
3. Iterate through test set (no augmentation)
4. Collect predictions and ground truth
5. Compute all metrics

**Per-Model Evaluation**:
- Evaluate each backbone individually
- Compare with fusion performance
- Analyze where fusion improves

**Visualization**:
- Confusion matrices (raw and normalized)
- ROC curves (per-class)
- Confidence distributions
- Agreement heatmaps

### 5.3 Out-of-Distribution (OOD) Testing

**OOD Dataset**: Farm insects (non-mosquito)

**Metrics**:
- OOD confidence (should be low)
- OOD entropy (should be high)
- Calibration score (ID vs OOD)
- Overconfidence score

**Expected Behavior**:
- ✅ Low confidence on OOD samples
- ✅ High entropy on OOD samples
- ✅ Clear separation from ID samples

---

## 6. Statistical Analysis

### 6.1 Significance Testing

**Null Hypothesis**: Fusion accuracy = Best individual model accuracy

**Test**: McNemar's test (paired predictions)

**Significance Level**: α = 0.05

### 6.2 Confidence Intervals

**Bootstrap Confidence Intervals** (95%):
- Accuracy
- Precision
- Recall
- F1-Score

**Method**: 1000 bootstrap samples

### 6.3 Ablation Studies

**Study 1**: Fusion vs Individual Models
- Compare fusion with each backbone
- Measure improvement

**Study 2**: Fusion Strategy
- Late fusion (implemented)
- vs Early fusion (baseline)
- vs Ensemble voting

**Study 3**: Training Strategy
- Three-phase (implemented)
- vs End-to-end from scratch
- vs Frozen backbones only

---

## 7. Reproducibility

### 7.1 Random Seed Control

```python
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
torch.backends.cudnn.deterministic = True
```

### 7.2 Environment Specification

- Python: 3.8+
- PyTorch: 1.10+
- CUDA: 11.3+
- Hardware: NVIDIA RTX 3090 (24GB VRAM)

### 7.3 Code Availability

- Complete codebase provided
- Detailed documentation
- Example scripts
- Trained checkpoints

---

## 8. Ethical Considerations

### 8.1 Data Ethics
- Dataset used with permission
- No personally identifiable information
- Publicly available data sources

### 8.2 Model Ethics
- Transparent methodology
- Reproducible results
- Open-source implementation
- Uncertainty quantification (avoids false confidence)

---

## Summary

This methodology provides a **comprehensive, reproducible framework** for multi-model fusion in image classification. Key strengths:

✅ **Rigorous data splitting** (no leakage)  
✅ **Multi-phase training** (optimal convergence)  
✅ **Comprehensive evaluation** (beyond accuracy)  
✅ **Statistical validation** (significance testing)  
✅ **Reproducibility** (fixed seeds, detailed docs)  
✅ **Interpretability** (agreement analysis, Grad-CAM)

This methodology enables both **high performance** and **deep understanding** of model behavior.

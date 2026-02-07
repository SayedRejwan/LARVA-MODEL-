# Technical Deep Dive: Every Function Explained

## Table of Contents
1. [Dataset Module (`dataset.py`)](#1-dataset-module-datasetpy)
2. [CNN Module (`cnn.py`)](#2-cnn-module-cnnpy)
3. [Fusion Module (`fusion.py`)](#3-fusion-module-fusionpy)
4. [Training Module (`train.py`)](#4-training-module-trainpy)
5. [Evaluation Module (`evaluate.py`)](#5-evaluation-module-evaluatepy)
6. [OOD Module (`ood.py`)](#6-ood-module-oodpy)
7. [GradCAM Module (`gradcam.py`)](#7-gradcam-module-gradcampy)
8. [Main Pipeline (`main.py`)](#8-main-pipeline-mainpy)

---

## 1. Dataset Module (`dataset.py`)

### Purpose
Handles all data loading, preprocessing, and augmentation for the Antigravity system.

### Class: `DatasetConfig`

**Purpose**: Centralized configuration for dataset paths and parameters

```python
class DatasetConfig:
    BASE_DIR = Path(r"F:\Larva New model\mosquito_base_dataset")
    TRAIN_DIR = BASE_DIR / "train"
    TEST_DIR = BASE_DIR / "test"
    EVAL_DIR = BASE_DIR / "eval"
    IMG_SIZE = 224
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    CLASSES = None
```

**Attributes**:
- `BASE_DIR`: Root directory of dataset
- `TRAIN_DIR`, `TEST_DIR`, `EVAL_DIR`: Split directories
- `IMG_SIZE`: Image dimensions (224×224 for ImageNet compatibility)
- `BATCH_SIZE`: Number of images per batch
- `NUM_WORKERS`: Parallel data loading threads
- `CLASSES`: Auto-populated class names

**Design Decision**: Using `Path` objects for cross-platform compatibility

---

### Function: `get_transforms(augment=True)`

**Purpose**: Create image preprocessing and augmentation pipelines

**Parameters**:
- `augment` (bool): Whether to apply data augmentation

**Returns**: `torchvision.transforms.Compose` object

**Implementation**:

```python
def get_transforms(augment=True):
    if augment:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
```

**Technical Details**:

1. **Resize**: Ensures all images are 224×224
   - Why 224? Standard for ImageNet-pretrained models

2. **RandomHorizontalFlip** (p=0.5):
   - 50% chance of horizontal flip
   - Rationale: Mosquito orientation is arbitrary

3. **RandomRotation** (±15°):
   - Rotates image randomly within ±15 degrees
   - Rationale: Larvae can be photographed at any angle

4. **ColorJitter**:
   - Brightness: ±20% variation
   - Contrast: ±20% variation
   - Saturation: ±20% variation
   - Rationale: Simulates different lighting conditions

5. **ToTensor**: Converts PIL Image to PyTorch tensor [0, 1]

6. **Normalize**: Standardizes using ImageNet statistics
   - Mean: [0.485, 0.456, 0.406] (RGB)
   - Std: [0.229, 0.224, 0.225] (RGB)
   - Formula: `(pixel - mean) / std`

**Why ImageNet normalization?**
- Pretrained models expect this normalization
- Ensures proper activation ranges

---

### Function: `get_dataloaders(batch_size=None)`

**Purpose**: Create DataLoader objects for all dataset splits

**Parameters**:
- `batch_size` (int, optional): Override default batch size

**Returns**: Dictionary with keys `'train'`, `'test'`, `'eval'`

**Implementation Flow**:

1. **Create ImageFolder datasets**:
```python
train_dataset = datasets.ImageFolder(
    root=str(DatasetConfig.TRAIN_DIR),
    transform=get_transforms(augment=True)
)
```
- `ImageFolder`: Automatically creates labels from folder structure
- `transform`: Applied on-the-fly during loading

2. **Store class names**:
```python
DatasetConfig.CLASSES = train_dataset.classes
```
- Auto-detected from folder names
- Ensures consistent ordering

3. **Create DataLoaders**:
```python
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,           # Random order for training
    num_workers=4,          # Parallel loading
    pin_memory=True         # Faster GPU transfer
)
```

**Technical Details**:

- **shuffle=True** (training): Randomizes batch order
  - Prevents learning order-dependent patterns
  - Improves generalization

- **shuffle=False** (test/eval): Consistent evaluation
  - Reproducible results
  - Easier debugging

- **num_workers=4**: Parallel data loading
  - Prevents GPU starvation
  - Overlaps data loading with computation

- **pin_memory=True**: Faster CPU→GPU transfer
  - Uses page-locked memory
  - Significant speedup on GPU

---

### Function: `get_ood_loader(ood_path, batch_size=None)`

**Purpose**: Create DataLoader for Out-of-Distribution data

**Parameters**:
- `ood_path` (str/Path): Path to OOD dataset
- `batch_size` (int, optional): Batch size

**Returns**: DataLoader for OOD data

**Key Difference from ID loader**:
- No augmentation (evaluate on clean OOD data)
- Labels may not match ID classes (that's okay)

**Usage**:
```python
ood_loader = get_ood_loader("path/to/farm_insects")
# Model will produce predictions, but we analyze confidence, not accuracy
```

---

### Function: `get_dataset_info()`

**Purpose**: Get comprehensive dataset statistics

**Returns**: Dictionary with dataset information

**Output**:
```python
{
    'train_size': 42971,
    'test_size': 12276,
    'eval_size': 6145,
    'total_size': 61392,
    'num_classes': 7,
    'classes': ['Ae-aegypti', 'Ae-albopictus', ...],
    'img_size': 224,
    'batch_size': 32
}
```

**Use Cases**:
- Verification of data split
- Documentation
- Model initialization (num_classes)

---

## 2. CNN Module (`cnn.py`)

### Purpose
Implements custom CNN architectures trained from scratch.

### Class: `CustomCNN`

**Purpose**: Simple CNN providing different inductive bias from pretrained models

**Architecture Design Philosophy**:
- **Intentionally simple**: Acts as regularizer in fusion
- **From scratch**: No ImageNet bias
- **Lightweight**: ~100K parameters vs 43M (EfficientNet)

**Architecture**:

```python
Input: [batch, 3, 224, 224]
  ↓
Block 1: Conv(3→32) + BN + ReLU + MaxPool
  Output: [batch, 32, 112, 112]
  ↓
Block 2: Conv(32→64) + BN + ReLU + MaxPool
  Output: [batch, 64, 56, 56]
  ↓
Block 3: Conv(64→128) + BN + ReLU + AdaptiveAvgPool
  Output: [batch, 128, 1, 1]
  ↓
Flatten: [batch, 128]
  ↓
Linear(128→7)
  Output: [batch, 7]
```

**Layer-by-Layer Explanation**:

#### Block 1:
```python
nn.Conv2d(3, 32, kernel_size=3, padding=1)
```
- **Input channels**: 3 (RGB)
- **Output channels**: 32 feature maps
- **Kernel size**: 3×3
- **Padding**: 1 (preserves spatial dimensions)
- **Output**: [batch, 32, 224, 224]

```python
nn.BatchNorm2d(32)
```
- Normalizes activations across batch
- Stabilizes training
- Reduces internal covariate shift

```python
nn.ReLU(inplace=True)
```
- Activation function: max(0, x)
- `inplace=True`: Saves memory by modifying input directly

```python
nn.MaxPool2d(kernel_size=2, stride=2)
```
- Downsamples by factor of 2
- Takes maximum value in 2×2 window
- **Output**: [batch, 32, 112, 112]

**Why MaxPool?**
- Spatial invariance
- Reduces computation
- Prevents overfitting

#### Block 2 & 3: Similar structure with increasing channels

#### Adaptive Average Pooling:
```python
nn.AdaptiveAvgPool2d((1, 1))
```
- Pools to fixed 1×1 output regardless of input size
- **Output**: [batch, 128, 1, 1]
- **Advantage**: Input size flexibility

#### Classifier:
```python
nn.Linear(128, num_classes)
```
- Simple linear layer
- No hidden layers (intentionally simple)

---

### Method: `_initialize_weights()`

**Purpose**: Initialize network weights for optimal training

**Implementation**:

```python
def _initialize_weights(self):
    for m in self.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
```

**Technical Details**:

1. **Kaiming (He) Initialization** for Conv layers:
   - Designed for ReLU activations
   - Prevents vanishing/exploding gradients
   - Formula: `std = sqrt(2 / fan_out)`

2. **BatchNorm Initialization**:
   - Weight: 1 (identity transform initially)
   - Bias: 0

3. **Linear Layer Initialization**:
   - Normal distribution: mean=0, std=0.01
   - Small initial weights prevent saturation

**Why this matters**:
- Proper initialization is critical for from-scratch training
- Pretrained models already have good weights
- Bad initialization → slow/failed convergence

---

### Method: `forward(x)`

**Purpose**: Forward pass through the network

**Input**: `x` [batch_size, 3, H, W]  
**Output**: `logits` [batch_size, num_classes]

**Implementation**:
```python
def forward(self, x):
    x = self.features(x)      # [batch, 128, 1, 1]
    x = x.view(x.size(0), -1) # [batch, 128] (flatten)
    x = self.classifier(x)     # [batch, 7]
    return x
```

**Key Point**: Returns logits, not probabilities
- Softmax applied later during loss computation
- More numerically stable

---

### Class: `ImprovedCustomCNN`

**Purpose**: Deeper custom CNN for ablation studies

**Differences from `CustomCNN`:
- More convolutional layers (6 vs 3)
- Deeper classifier (2 layers vs 1)
- More parameters (~500K vs ~100K)
- Dropout in classifier

**When to use**:
- Ablation study: Does deeper custom CNN improve fusion?
- Comparison: From-scratch depth vs pretrained transfer

---

### Function: `get_custom_cnn(num_classes=7, improved=False)`

**Purpose**: Factory function for creating custom CNNs

**Parameters**:
- `num_classes`: Number of output classes
- `improved`: Use improved version

**Returns**: CustomCNN or ImprovedCustomCNN instance

**Design Pattern**: Factory pattern for flexibility

---

## 3. Fusion Module (`fusion.py`)

### Purpose
Implements late fusion architecture combining three models.

### Class: `FusionModel`

**Purpose**: Combine EfficientNet-B6, ResNet-18, and Custom CNN

**Architecture Philosophy**:
- **Late fusion**: Combine at decision level (logits)
- **Preserve individual outputs**: Enable per-model analysis
- **Learnable combination**: MLP learns optimal weights

**Initialization**:

```python
def __init__(self, effnet, resnet, cnn, num_classes=7, freeze_backbone=False):
    self.effnet = effnet
    self.resnet = resnet
    self.cnn = cnn
    
    if freeze_backbone:
        self._freeze_model(self.effnet)
        self._freeze_model(self.resnet)
    
    self.fusion = nn.Sequential(
        nn.Linear(num_classes * 3, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(256, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes)
    )
```

**Parameters Explained**:

- `effnet`, `resnet`, `cnn`: Pre-initialized models
- `num_classes`: Output classes (7 for mosquito species)
- `freeze_backbone`: Whether to freeze pretrained models

**Fusion Head Design**:

```
Input: 21-dim (7 logits × 3 models)
  ↓
Linear(21 → 256) + ReLU + Dropout(0.5)
  ↓
Linear(256 → 128) + ReLU + Dropout(0.3)
  ↓
Linear(128 → 7)
  ↓
Output: 7-dim (final logits)
```

**Design Decisions**:

1. **Why 256 → 128 → 7?**
   - Gradual dimensionality reduction
   - Sufficient capacity to learn complex combinations
   - Not too large (prevent overfitting)

2. **Why Dropout(0.5, 0.3)?**
   - Prevents overfitting to specific model outputs
   - Higher dropout early (0.5) for regularization
   - Lower dropout later (0.3) to preserve information

3. **Why ReLU?**
   - Non-linearity enables complex combinations
   - Fast computation
   - Well-established

---

### Method: `_freeze_model(model)`

**Purpose**: Freeze all parameters in a model

**Implementation**:
```python
def _freeze_model(self, model):
    for param in model.parameters():
        param.requires_grad = False
```

**Effect**:
- Parameters won't be updated during backpropagation
- Saves memory (no gradient storage)
- Faster training (fewer computations)

**When used**:
- Phase 2: Fusion head training only
- Prevents catastrophic forgetting

---

### Method: `_initialize_fusion_head()`

**Purpose**: Initialize fusion MLP weights

**Implementation**:
```python
def _initialize_fusion_head(self):
    for m in self.fusion.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)
```

**Xavier Initialization**:
- Designed for linear layers with sigmoid/tanh
- Also works well with ReLU
- Formula: `U(-sqrt(6/(fan_in + fan_out)), sqrt(6/(fan_in + fan_out)))`

**Why Xavier here?**
- Fusion head is relatively shallow
- Xavier provides good starting point
- Prevents gradient issues

---

### Method: `forward(x, return_individual=False)`

**Purpose**: Forward pass through fusion model

**Parameters**:
- `x`: Input tensor [batch, 3, 224, 224]
- `return_individual`: Return individual model outputs

**Returns**:
- If `return_individual=False`: Fused logits [batch, 7]
- If `return_individual=True`: Dict with all outputs

**Implementation**:

```python
def forward(self, x, return_individual=False):
    # Get individual model outputs
    effnet_logits = self.effnet(x)  # [batch, 7]
    resnet_logits = self.resnet(x)  # [batch, 7]
    cnn_logits = self.cnn(x)        # [batch, 7]
    
    # Concatenate logits
    concatenated = torch.cat([effnet_logits, resnet_logits, cnn_logits], dim=1)
    # [batch, 21]
    
    # Fusion head
    fused_logits = self.fusion(concatenated)  # [batch, 7]
    
    if return_individual:
        return {
            'fused': fused_logits,
            'effnet': effnet_logits,
            'resnet': resnet_logits,
            'cnn': cnn_logits
        }
    else:
        return fused_logits
```

**Key Points**:

1. **Parallel execution**: All three models run independently
2. **Concatenation**: `torch.cat(..., dim=1)` along feature dimension
3. **Flexible output**: Can return individual or fused only

**Use Cases**:
- Training: `return_individual=False` (faster)
- Analysis: `return_individual=True` (detailed)

---

### Method: `get_individual_predictions(x)`

**Purpose**: Get detailed predictions from all models

**Returns**: Dictionary with logits, probabilities, predictions, confidence

**Implementation**:

```python
def get_individual_predictions(self, x):
    with torch.no_grad():  # No gradient computation
        outputs = self.forward(x, return_individual=True)
        
        result = {}
        for model_name, logits in outputs.items():
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            confidence = probs.max(dim=1)[0]
            
            result[model_name] = {
                'logits': logits,
                'probs': probs,
                'preds': preds,
                'confidence': confidence
            }
        
        return result
```

**Output Structure**:
```python
{
    'effnet': {
        'logits': tensor([...]),      # Raw outputs
        'probs': tensor([...]),        # Softmax probabilities
        'preds': tensor([...]),        # Predicted classes
        'confidence': tensor([...])    # Max probability
    },
    'resnet': {...},
    'cnn': {...},
    'fused': {...}
}
```

**Use Cases**:
- Agreement analysis
- Per-model evaluation
- Debugging
- Visualization

---

### Method: `get_agreement_score(x)`

**Purpose**: Calculate agreement between models

**Returns**: Dictionary with agreement statistics

**Implementation**:

```python
def get_agreement_score(self, x):
    predictions = self.get_individual_predictions(x)
    
    effnet_preds = predictions['effnet']['preds']
    resnet_preds = predictions['resnet']['preds']
    cnn_preds = predictions['cnn']['preds']
    fused_preds = predictions['fused']['preds']
    
    # Pairwise agreement
    eff_res_agree = (effnet_preds == resnet_preds).float().mean().item()
    eff_cnn_agree = (effnet_preds == cnn_preds).float().mean().item()
    res_cnn_agree = (resnet_preds == cnn_preds).float().mean().item()
    
    # All three agree
    all_agree = ((effnet_preds == resnet_preds) & 
                 (resnet_preds == cnn_preds)).float().mean().item()
    
    # Fusion agrees with majority
    majority_vote = torch.mode(torch.stack([effnet_preds, resnet_preds, cnn_preds]), dim=0)[0]
    fusion_majority_agree = (fused_preds == majority_vote).float().mean().item()
    
    return {
        'effnet_resnet': eff_res_agree,
        'effnet_cnn': eff_cnn_agree,
        'resnet_cnn': res_cnn_agree,
        'all_three': all_agree,
        'fusion_majority': fusion_majority_agree
    }
```

**Metrics Explained**:

1. **Pairwise Agreement**:
   - `(pred_A == pred_B).float().mean()`
   - Proportion of samples where two models agree
   - Range: [0, 1]

2. **Three-way Agreement**:
   - `(A == B) & (B == C)`
   - All three models predict same class
   - Lower than pairwise (more restrictive)

3. **Majority Vote**:
   - `torch.mode(...)`: Most common prediction
   - Baseline ensemble method

4. **Fusion-Majority Agreement**:
   - Does learned fusion agree with simple voting?
   - High agreement = fusion learns similar strategy
   - Low agreement = fusion finds better combination

**Interpretation**:
- High agreement on correct predictions = good diversity
- High agreement on incorrect predictions = shared blind spots
- Fusion should ideally correct disagreements

---

### Function: `create_effnet_b6(num_classes=7, pretrained=True)`

**Purpose**: Create EfficientNet-B6 model

**Implementation**:
```python
def create_effnet_b6(num_classes=7, pretrained=True):
    if pretrained:
        model = EfficientNet.from_pretrained('efficientnet-b6', num_classes=num_classes)
    else:
        model = EfficientNet.from_name('efficientnet-b6', num_classes=num_classes)
    return model
```

**Technical Details**:

- **Pretrained**: Loads ImageNet weights
  - Final layer automatically adjusted to `num_classes`
  - Transfer learning ready

- **From name**: Random initialization
  - For ablation studies
  - Rarely used (pretrained is better)

**EfficientNet-B6 Specs**:
- Parameters: ~43M
- Input: 224×224 (can handle larger)
- Compound scaling: depth, width, resolution

---

### Function: `create_resnet18(num_classes=7, pretrained=True)`

**Purpose**: Create ResNet-18 model

**Implementation**:
```python
def create_resnet18(num_classes=7, pretrained=True):
    model = models.resnet18(pretrained=pretrained)
    num_features = model.fc.in_features  # 512
    model.fc = nn.Linear(num_features, num_classes)
    return model
```

**Technical Details**:

1. **Load pretrained**: `models.resnet18(pretrained=True)`
   - Loads ImageNet weights
   - Original final layer: 512 → 1000

2. **Replace final layer**:
   - `model.fc.in_features`: Get input size (512)
   - `nn.Linear(512, num_classes)`: New layer
   - Randomly initialized (rest is pretrained)

**Why replace final layer?**
- Original: 1000 classes (ImageNet)
- Our task: 7 classes (mosquito species)
- Must match output dimensions

---

### Function: `create_fusion_model(...)`

**Purpose**: Factory function to create complete fusion model

**Parameters**:
- `num_classes`: Output classes
- `custom_cnn_improved`: Use improved custom CNN
- `freeze_backbone`: Freeze pretrained models

**Implementation**:
```python
def create_fusion_model(num_classes=7, custom_cnn_improved=False, freeze_backbone=False):
    from .cnn import get_custom_cnn
    
    # Create individual models
    effnet = create_effnet_b6(num_classes=num_classes, pretrained=True)
    resnet = create_resnet18(num_classes=num_classes, pretrained=True)
    cnn = get_custom_cnn(num_classes=num_classes, improved=custom_cnn_improved)
    
    # Create fusion model
    fusion_model = FusionModel(
        effnet=effnet,
        resnet=resnet,
        cnn=cnn,
        num_classes=num_classes,
        freeze_backbone=freeze_backbone
    )
    
    return fusion_model
```

**Usage**:
```python
# Phase 1: Train individual models separately
# Phase 2: Create fusion with frozen backbones
model = create_fusion_model(freeze_backbone=True)

# Phase 3: Unfreeze for end-to-end training
model = create_fusion_model(freeze_backbone=False)
```

---

## Summary of Key Design Decisions

### 1. Late Fusion (vs Early/Middle)
**Decision**: Concatenate logits, not features  
**Rationale**:
- ✅ Preserves individual model outputs
- ✅ Enables per-model analysis
- ✅ Simpler architecture
- ✅ Easier to debug

### 2. Logits (vs Probabilities)
**Decision**: Concatenate logits, not softmax outputs  
**Rationale**:
- ✅ More information (unbounded)
- ✅ Better gradient flow
- ✅ Numerical stability

### 3. MLP Fusion Head (vs Simple Averaging)
**Decision**: Learnable fusion weights  
**Rationale**:
- ✅ Adapts to model strengths
- ✅ Can learn complex combinations
- ✅ Better than fixed weights

### 4. Three-Phase Training (vs End-to-End)
**Decision**: Individual → Fusion → Fine-tune  
**Rationale**:
- ✅ Stable convergence
- ✅ Prevents catastrophic forgetting
- ✅ Better final performance

---

This technical deep dive provides **complete understanding** of every function, design decision, and implementation detail in the Antigravity fusion system.

"""
Antigravity Fusion System
Research-grade mosquito classification with bias fusion
"""

__version__ = "1.0.0"
__author__ = "Antigravity Research Team"

from .dataset import get_dataloaders, get_ood_loader, get_dataset_info, DatasetConfig
from .cnn import CustomCNN, ImprovedCustomCNN, get_custom_cnn
from .fusion import FusionModel, create_fusion_model, create_effnet_b6, create_resnet18
from .train import Trainer, FusionTrainer, train_individual_models
from .evaluate import Evaluator
from .ood import OODAnalyzer
from .gradcam import GradCAM, generate_gradcam_samples, get_target_layer

__all__ = [
    # Dataset
    'get_dataloaders',
    'get_ood_loader',
    'get_dataset_info',
    'DatasetConfig',
    
    # Models
    'CustomCNN',
    'ImprovedCustomCNN',
    'get_custom_cnn',
    'FusionModel',
    'create_fusion_model',
    'create_effnet_b6',
    'create_resnet18',
    
    # Training
    'Trainer',
    'FusionTrainer',
    'train_individual_models',
    
    # Evaluation
    'Evaluator',
    
    # OOD Analysis
    'OODAnalyzer',
    
    # Visualization
    'GradCAM',
    'generate_gradcam_samples',
    'get_target_layer',
]

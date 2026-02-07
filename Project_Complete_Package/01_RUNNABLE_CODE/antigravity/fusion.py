"""
Fusion Model - Late fusion architecture
Combines EfficientNet-B6, ResNet-18, and Custom CNN
"""

import torch
import torch.nn as nn
from torchvision import models
from efficientnet_pytorch import EfficientNet


class FusionModel(nn.Module):
    """
    Late Fusion Model combining three architectures:
    1. EfficientNet-B6 (pretrained on ImageNet)
    2. ResNet-18 (pretrained on ImageNet)
    3. Custom CNN (trained from scratch)
    
    Architecture:
    - Each model produces logits independently
    - Logits are concatenated (21-dim for 7 classes)
    - Fusion head (MLP) produces final prediction
    
    Benefits:
    - Preserves individual model behavior
    - Enables ROC analysis per model
    - Studies agreement/disagreement patterns
    - Detects overconfidence
    """
    
    def __init__(self, effnet, resnet, cnn, num_classes=7, freeze_backbone=False):
        """
        Args:
            effnet: EfficientNet model
            resnet: ResNet model
            cnn: Custom CNN model
            num_classes: Number of output classes
            freeze_backbone: Whether to freeze pretrained backbones
        """
        super(FusionModel, self).__init__()
        
        self.num_classes = num_classes
        self.effnet = effnet
        self.resnet = resnet
        self.cnn = cnn
        
        # Optionally freeze pretrained models
        if freeze_backbone:
            self._freeze_model(self.effnet)
            self._freeze_model(self.resnet)
        
        # Fusion head: 3 * num_classes -> num_classes
        self.fusion = nn.Sequential(
            nn.Linear(num_classes * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
        # Initialize fusion head
        self._initialize_fusion_head()
    
    def _freeze_model(self, model):
        """Freeze all parameters in a model"""
        for param in model.parameters():
            param.requires_grad = False
    
    def _initialize_fusion_head(self):
        """Initialize fusion head weights"""
        for m in self.fusion.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x, return_individual=False):
        """
        Forward pass through fusion model
        
        Args:
            x: Input tensor [batch_size, 3, H, W]
            return_individual: If True, return individual model outputs
        
        Returns:
            If return_individual=False:
                fused_logits: Final fused predictions [batch_size, num_classes]
            If return_individual=True:
                dict with 'fused', 'effnet', 'resnet', 'cnn' logits
        """
        # Get individual model outputs
        effnet_logits = self.effnet(x)
        resnet_logits = self.resnet(x)
        cnn_logits = self.cnn(x)
        
        # Concatenate logits
        concatenated = torch.cat([effnet_logits, resnet_logits, cnn_logits], dim=1)
        
        # Fusion head
        fused_logits = self.fusion(concatenated)
        
        if return_individual:
            return {
                'fused': fused_logits,
                'effnet': effnet_logits,
                'resnet': resnet_logits,
                'cnn': cnn_logits
            }
        else:
            return fused_logits
    
    def get_individual_predictions(self, x):
        """
        Get predictions from all individual models
        
        Returns:
            dict: Contains logits, probabilities, and predictions for each model
        """
        with torch.no_grad():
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
    
    def get_agreement_score(self, x):
        """
        Calculate agreement between models
        
        Returns:
            dict: Agreement statistics
        """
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
    
    def get_num_params(self):
        """Get total number of parameters"""
        return sum(p.numel() for p in self.parameters())
    
    def get_trainable_params(self):
        """Get number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_effnet_b6(num_classes=7, pretrained=True):
    """Create EfficientNet-B6 model"""
    if pretrained:
        model = EfficientNet.from_pretrained('efficientnet-b6', num_classes=num_classes)
    else:
        model = EfficientNet.from_name('efficientnet-b6', num_classes=num_classes)
    return model


def create_resnet18(num_classes=7, pretrained=True):
    """Create ResNet-18 model"""
    model = models.resnet18(pretrained=pretrained)
    # Replace final layer
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    return model


def create_fusion_model(num_classes=7, custom_cnn_improved=False, freeze_backbone=False):
    """
    Factory function to create complete fusion model
    
    Args:
        num_classes: Number of output classes
        custom_cnn_improved: Use improved custom CNN
        freeze_backbone: Freeze pretrained models
    
    Returns:
        FusionModel instance
    """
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


if __name__ == "__main__":
    # Test fusion model
    print("="*80)
    print("FUSION MODEL MODULE TEST")
    print("="*80)
    
    from cnn import get_custom_cnn
    
    # Create models
    effnet = create_effnet_b6(num_classes=7)
    resnet = create_resnet18(num_classes=7)
    cnn = get_custom_cnn(num_classes=7)
    
    # Create fusion
    fusion = FusionModel(effnet, resnet, cnn, num_classes=7)
    
    print(f"\n📊 Fusion Model:")
    print(f"  Total parameters: {fusion.get_num_params():,}")
    print(f"  Trainable parameters: {fusion.get_trainable_params():,}")
    
    # Test forward pass
    dummy_input = torch.randn(4, 3, 224, 224)
    
    # Test basic forward
    output = fusion(dummy_input)
    print(f"\n  Input shape: {dummy_input.shape}")
    print(f"  Fused output shape: {output.shape}")
    
    # Test individual outputs
    outputs = fusion(dummy_input, return_individual=True)
    print(f"\n  Individual outputs:")
    for name, logits in outputs.items():
        print(f"    {name}: {logits.shape}")
    
    # Test agreement
    agreement = fusion.get_agreement_score(dummy_input)
    print(f"\n  Agreement scores:")
    for key, value in agreement.items():
        print(f"    {key}: {value:.3f}")
    
    print("\n✅ Fusion model ready!")

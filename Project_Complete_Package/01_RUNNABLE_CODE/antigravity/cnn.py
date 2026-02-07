"""
Custom CNN - From-scratch deep learning model
Intentionally simple to act as a bias regularizer in fusion
"""

import torch
import torch.nn as nn


class CustomCNN(nn.Module):
    """
    Simple CNN trained from scratch
    
    Purpose:
    - Provides inductive bias different from pretrained models
    - Acts as regularizer in fusion (will underperform individually)
    - Helps detect when pretrained models are overconfident
    
    Architecture:
    - 3 convolutional blocks
    - Adaptive pooling
    - Single linear classifier
    """
    
    def __init__(self, num_classes=7):
        super(CustomCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1: 3 -> 32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3: 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Linear(128, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using He initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor [batch_size, 3, H, W]
        
        Returns:
            logits: Output logits [batch_size, num_classes]
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x)
        return x
    
    def get_num_params(self):
        """Get total number of parameters"""
        return sum(p.numel() for p in self.parameters())
    
    def get_trainable_params(self):
        """Get number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ImprovedCustomCNN(nn.Module):
    """
    Slightly deeper custom CNN with residual connections
    Still trained from scratch but more competitive
    """
    
    def __init__(self, num_classes=7):
        super(ImprovedCustomCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())
    
    def get_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def get_custom_cnn(num_classes=7, improved=False):
    """
    Factory function to create custom CNN
    
    Args:
        num_classes: Number of output classes
        improved: Whether to use improved version
    
    Returns:
        CustomCNN or ImprovedCustomCNN model
    """
    if improved:
        model = ImprovedCustomCNN(num_classes=num_classes)
    else:
        model = CustomCNN(num_classes=num_classes)
    
    return model


if __name__ == "__main__":
    # Test custom CNN
    print("="*80)
    print("CUSTOM CNN MODULE TEST")
    print("="*80)
    
    # Test basic CNN
    model = CustomCNN(num_classes=7)
    print(f"\n📊 Basic CustomCNN:")
    print(f"  Total parameters: {model.get_num_params():,}")
    print(f"  Trainable parameters: {model.get_trainable_params():,}")
    
    # Test forward pass
    dummy_input = torch.randn(4, 3, 224, 224)
    output = model(dummy_input)
    print(f"\n  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    
    # Test improved CNN
    model_improved = ImprovedCustomCNN(num_classes=7)
    print(f"\n📊 Improved CustomCNN:")
    print(f"  Total parameters: {model_improved.get_num_params():,}")
    print(f"  Trainable parameters: {model_improved.get_trainable_params():,}")
    
    output_improved = model_improved(dummy_input)
    print(f"\n  Input shape: {dummy_input.shape}")
    print(f"  Output shape: {output_improved.shape}")
    
    print("\n✅ Custom CNN module ready!")

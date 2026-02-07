"""
GradCAM visualization module
Provides visual explanations for model predictions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM)
    Visualizes which regions of the image the model focuses on
    """
    
    def __init__(self, model, target_layer, device='cuda'):
        """
        Args:
            model: PyTorch model
            target_layer: Layer to compute gradients from (usually last conv layer)
            device: Device to run on
        """
        self.model = model.to(device)
        self.device = device
        self.target_layer = target_layer
        
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
        
        self.model.eval()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)
    
    def generate_cam(self, input_tensor, target_class=None):
        """
        Generate CAM for input image
        
        Args:
            input_tensor: Input image tensor [1, 3, H, W]
            target_class: Target class index (if None, use predicted class)
        
        Returns:
            cam: Class activation map [H, W]
            pred_class: Predicted class
        """
        # Forward pass
        output = self.model(input_tensor)
        
        # Get predicted class if not specified
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for target class
        class_loss = output[0, target_class]
        class_loss.backward()
        
        # Get gradients and activations
        gradients = self.gradients[0].cpu().numpy()  # [C, H, W]
        activations = self.activations[0].cpu().numpy()  # [C, H, W]
        
        # Global average pooling of gradients
        weights = np.mean(gradients, axis=(1, 2))  # [C]
        
        # Weighted combination of activation maps
        cam = np.zeros(activations.shape[1:], dtype=np.float32)  # [H, W]
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU
        cam = np.maximum(cam, 0)
        
        # Normalize
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam, target_class
    
    def visualize(self, image, cam, alpha=0.5):
        """
        Overlay CAM on original image
        
        Args:
            image: Original image (numpy array, RGB, [H, W, 3])
            cam: Class activation map [H, W]
            alpha: Transparency of overlay
        
        Returns:
            overlayed: Image with CAM overlay
        """
        # Resize CAM to match image size
        h, w = image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Convert CAM to heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Normalize image to [0, 255]
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        # Overlay
        overlayed = cv2.addWeighted(image, 1-alpha, heatmap, alpha, 0)
        
        return overlayed, heatmap
    
    def save_visualization(self, image, cam, save_path, pred_class, class_names, 
                          confidence=None, true_label=None):
        """
        Save GradCAM visualization with annotations
        
        Args:
            image: Original image
            cam: Class activation map
            save_path: Path to save visualization
            pred_class: Predicted class index
            class_names: List of class names
            confidence: Prediction confidence
            true_label: True label (optional)
        """
        overlayed, heatmap = self.visualize(image, cam)
        
        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Heatmap
        axes[1].imshow(heatmap)
        axes[1].set_title('GradCAM Heatmap', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(overlayed)
        title = f'Prediction: {class_names[pred_class]}'
        if confidence is not None:
            title += f'\nConfidence: {confidence:.3f}'
        if true_label is not None:
            title += f'\nTrue: {class_names[true_label]}'
            if pred_class == true_label:
                title += ' ✓'
            else:
                title += ' ✗'
        axes[2].set_title(title, fontsize=12, fontweight='bold')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()


def get_target_layer(model, model_type='efficientnet'):
    """
    Get the target layer for GradCAM based on model type
    
    Args:
        model: PyTorch model
        model_type: 'efficientnet', 'resnet', or 'custom'
    
    Returns:
        target_layer: Layer to use for GradCAM
    """
    if model_type == 'efficientnet':
        # EfficientNet: Last conv layer
        return model._conv_head
    elif model_type == 'resnet':
        # ResNet: layer4 (last residual block)
        return model.layer4[-1]
    elif model_type == 'custom':
        # Custom CNN: Last conv layer in features
        return model.features[-2]  # Before AdaptiveAvgPool2d
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def generate_gradcam_samples(model, dataloader, class_names, num_samples=10,
                            save_dir='results/gradcam', model_type='efficientnet',
                            device='cuda'):
    """
    Generate GradCAM visualizations for sample images
    
    Args:
        model: PyTorch model
        dataloader: DataLoader
        class_names: List of class names
        num_samples: Number of samples to visualize
        save_dir: Directory to save visualizations
        model_type: Type of model for layer selection
        device: Device to run on
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    
    # Get target layer
    target_layer = get_target_layer(model, model_type)
    
    # Create GradCAM
    gradcam = GradCAM(model, target_layer, device=device)
    
    # Denormalization for visualization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    count = 0
    for images, labels in tqdm(dataloader, desc="Generating GradCAM"):
        if count >= num_samples:
            break
        
        for i in range(images.size(0)):
            if count >= num_samples:
                break
            
            # Get single image
            image_tensor = images[i:i+1].to(device)
            true_label = labels[i].item()
            
            # Generate CAM
            cam, pred_class = gradcam.generate_cam(image_tensor)
            
            # Get confidence
            with torch.no_grad():
                output = model(image_tensor)
                probs = torch.softmax(output, dim=1)
                confidence = probs[0, pred_class].item()
            
            # Denormalize image for visualization
            image_np = images[i].cpu().numpy().transpose(1, 2, 0)
            image_np = std * image_np + mean
            image_np = np.clip(image_np, 0, 1)
            image_np = (image_np * 255).astype(np.uint8)
            
            # Save visualization
            save_path = save_dir / f'gradcam_{count:03d}.png'
            gradcam.save_visualization(
                image_np, cam, save_path, pred_class, class_names,
                confidence=confidence, true_label=true_label
            )
            
            count += 1
    
    print(f"\n✓ Generated {count} GradCAM visualizations in {save_dir}")


if __name__ == "__main__":
    print("GradCAM module loaded successfully!")
    print("Use GradCAM class or generate_gradcam_samples() for visualizations.")

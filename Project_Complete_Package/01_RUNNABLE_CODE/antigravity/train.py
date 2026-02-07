"""
Training module for Antigravity fusion system
Supports training individual models and fusion model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from tqdm import tqdm
import time
from pathlib import Path


class Trainer:
    """
    Trainer class for individual models and fusion model
    """
    
    def __init__(self, model, device='cuda', model_name='model'):
        """
        Args:
            model: PyTorch model to train
            device: Device to train on ('cuda' or 'cpu')
            model_name: Name for saving checkpoints
        """
        self.model = model.to(device)
        self.device = device
        self.model_name = model_name
        
        self.criterion = nn.CrossEntropyLoss()
        self.best_acc = 0.0
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
    
    def train_epoch(self, train_loader, optimizer):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Training {self.model_name}")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    @torch.no_grad()
    def validate(self, val_loader):
        """Validate model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in tqdm(val_loader, desc=f"Validating {self.model_name}"):
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            # Forward pass
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, train_loader, val_loader, epochs=50, lr=0.001, 
              weight_decay=1e-4, scheduler_type='plateau', save_dir='checkpoints'):
        """
        Full training loop
        
        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            epochs: Number of epochs
            lr: Learning rate
            weight_decay: Weight decay for optimizer
            scheduler_type: 'plateau' or 'cosine'
            save_dir: Directory to save checkpoints
        """
        # Create save directory
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)
        
        # Optimizer
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        
        # Scheduler
        if scheduler_type == 'plateau':
            scheduler = ReduceLROnPlateau(
                optimizer, mode='max', factor=0.5, patience=5
            )
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        
        print(f"\n{'='*80}")
        print(f"Training {self.model_name}")
        print(f"{'='*80}")
        print(f"Epochs: {epochs}")
        print(f"Learning rate: {lr}")
        print(f"Weight decay: {weight_decay}")
        print(f"Scheduler: {scheduler_type}")
        print(f"Device: {self.device}")
        print(f"{'='*80}\n")
        
        start_time = time.time()
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 40)
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader, optimizer)
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            
            # Validate
            val_loss, val_acc = self.validate(val_loader)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)
            
            # Print epoch summary
            print(f"\nEpoch {epoch+1} Summary:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            
            # Update scheduler
            if scheduler_type == 'plateau':
                scheduler.step(val_acc)
            else:
                scheduler.step()
            
            # Save best model
            if val_acc > self.best_acc:
                self.best_acc = val_acc
                checkpoint_path = save_dir / f"{self.model_name}_best.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                }, checkpoint_path)
                print(f"  ✓ Saved best model (acc: {val_acc:.2f}%)")
        
        # Training complete
        elapsed_time = time.time() - start_time
        print(f"\n{'='*80}")
        print(f"Training Complete!")
        print(f"{'='*80}")
        print(f"Best validation accuracy: {self.best_acc:.2f}%")
        print(f"Total training time: {elapsed_time/60:.2f} minutes")
        print(f"{'='*80}\n")
        
        return {
            'best_acc': self.best_acc,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs,
            'training_time': elapsed_time
        }
    
    def load_checkpoint(self, checkpoint_path):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Loaded checkpoint from {checkpoint_path}")
        print(f"  Validation accuracy: {checkpoint['val_acc']:.2f}%")
        return checkpoint


class FusionTrainer(Trainer):
    """
    Specialized trainer for fusion model
    Can train in two modes:
    1. End-to-end: Train entire fusion model
    2. Fusion-only: Freeze individual models, train fusion head only
    """
    
    def __init__(self, fusion_model, device='cuda', model_name='fusion'):
        super().__init__(fusion_model, device, model_name)
    
    def train_fusion_only(self, train_loader, val_loader, epochs=20, lr=0.001):
        """
        Train only the fusion head, freeze individual models
        Useful when individual models are already trained
        """
        # Freeze individual models
        for param in self.model.effnet.parameters():
            param.requires_grad = False
        for param in self.model.resnet.parameters():
            param.requires_grad = False
        for param in self.model.cnn.parameters():
            param.requires_grad = False
        
        # Only fusion head is trainable
        print(f"\n🔒 Frozen individual models")
        print(f"📚 Training fusion head only")
        print(f"   Trainable params: {self.model.get_trainable_params():,}\n")
        
        return self.train(
            train_loader, val_loader, epochs=epochs, lr=lr,
            save_dir='checkpoints/fusion_only'
        )
    
    def train_end_to_end(self, train_loader, val_loader, epochs=30, lr=0.0001):
        """
        Train entire fusion model end-to-end
        Fine-tunes individual models along with fusion head
        """
        # Unfreeze all models
        for param in self.model.parameters():
            param.requires_grad = True
        
        print(f"\n🔓 All models trainable")
        print(f"📚 Training end-to-end")
        print(f"   Trainable params: {self.model.get_trainable_params():,}\n")
        
        return self.train(
            train_loader, val_loader, epochs=epochs, lr=lr,
            save_dir='checkpoints/end_to_end'
        )


def train_individual_models(train_loader, val_loader, num_classes=7, 
                           device='cuda', epochs=50):
    """
    Train all three individual models separately
    
    Returns:
        dict: Trained models
    """
    from .fusion import create_effnet_b6, create_resnet18
    from .cnn import get_custom_cnn
    
    results = {}
    
    # 1. Train EfficientNet-B6
    print("\n" + "="*80)
    print("TRAINING EFFICIENTNET-B6")
    print("="*80)
    effnet = create_effnet_b6(num_classes=num_classes, pretrained=True)
    effnet_trainer = Trainer(effnet, device=device, model_name='efficientnet_b6')
    results['effnet'] = effnet_trainer.train(
        train_loader, val_loader, epochs=epochs, lr=0.001
    )
    
    # 2. Train ResNet-18
    print("\n" + "="*80)
    print("TRAINING RESNET-18")
    print("="*80)
    resnet = create_resnet18(num_classes=num_classes, pretrained=True)
    resnet_trainer = Trainer(resnet, device=device, model_name='resnet18')
    results['resnet'] = resnet_trainer.train(
        train_loader, val_loader, epochs=epochs, lr=0.001
    )
    
    # 3. Train Custom CNN
    print("\n" + "="*80)
    print("TRAINING CUSTOM CNN")
    print("="*80)
    cnn = get_custom_cnn(num_classes=num_classes, improved=False)
    cnn_trainer = Trainer(cnn, device=device, model_name='custom_cnn')
    results['cnn'] = cnn_trainer.train(
        train_loader, val_loader, epochs=epochs, lr=0.001
    )
    
    return {
        'effnet': (effnet, results['effnet']),
        'resnet': (resnet, results['resnet']),
        'cnn': (cnn, results['cnn'])
    }


if __name__ == "__main__":
    print("Training module loaded successfully!")
    print("Use train_individual_models() or FusionTrainer for training.")

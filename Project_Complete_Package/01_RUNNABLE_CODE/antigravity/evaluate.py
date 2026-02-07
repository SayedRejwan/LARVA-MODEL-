"""
Evaluation module for Antigravity fusion system
Comprehensive metrics: Accuracy, ROC-AUC, Confusion Matrix, etc.
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
import json


class Evaluator:
    """
    Comprehensive model evaluator
    """
    
    def __init__(self, model, device='cuda', class_names=None):
        """
        Args:
            model: PyTorch model to evaluate
            device: Device to run evaluation on
            class_names: List of class names
        """
        self.model = model.to(device)
        self.device = device
        self.class_names = class_names
        self.model.eval()
    
    @torch.no_grad()
    def predict(self, dataloader):
        """
        Get predictions for entire dataset
        
        Returns:
            dict: Contains logits, probabilities, predictions, labels, confidences
        """
        all_logits = []
        all_labels = []
        
        for inputs, labels in tqdm(dataloader, desc="Predicting"):
            inputs = inputs.to(self.device)
            
            # Forward pass
            logits = self.model(inputs)
            
            all_logits.append(logits.cpu())
            all_labels.append(labels)
        
        # Concatenate all batches
        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        
        # Compute probabilities and predictions
        all_probs = torch.softmax(all_logits, dim=1)
        all_preds = torch.argmax(all_probs, dim=1)
        all_confidences = all_probs.max(dim=1)[0]
        
        return {
            'logits': all_logits.numpy(),
            'probs': all_probs.numpy(),
            'preds': all_preds.numpy(),
            'labels': all_labels.numpy(),
            'confidences': all_confidences.numpy()
        }
    
    def compute_metrics(self, predictions):
        """
        Compute comprehensive metrics
        
        Args:
            predictions: Output from predict()
        
        Returns:
            dict: All metrics
        """
        preds = predictions['preds']
        labels = predictions['labels']
        probs = predictions['probs']
        confidences = predictions['confidences']
        
        # Basic metrics
        accuracy = accuracy_score(labels, preds)
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, preds, average='weighted'
        )
        
        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, support_per_class = \
            precision_recall_fscore_support(labels, preds, average=None)
        
        # Confusion matrix
        cm = confusion_matrix(labels, preds)
        
        # ROC-AUC (one-vs-rest)
        try:
            roc_auc = roc_auc_score(labels, probs, multi_class='ovr', average='weighted')
            roc_auc_per_class = roc_auc_score(labels, probs, multi_class='ovr', average=None)
        except:
            roc_auc = 0.0
            roc_auc_per_class = [0.0] * len(self.class_names)
        
        # Confidence statistics
        mean_confidence = confidences.mean()
        std_confidence = confidences.std()
        
        # Correct vs incorrect confidence
        correct_mask = (preds == labels)
        correct_confidence = confidences[correct_mask].mean() if correct_mask.any() else 0.0
        incorrect_confidence = confidences[~correct_mask].mean() if (~correct_mask).any() else 0.0
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'mean_confidence': mean_confidence,
            'std_confidence': std_confidence,
            'correct_confidence': correct_confidence,
            'incorrect_confidence': incorrect_confidence,
            'per_class': {
                'precision': precision_per_class.tolist(),
                'recall': recall_per_class.tolist(),
                'f1': f1_per_class.tolist(),
                'support': support_per_class.tolist(),
                'roc_auc': roc_auc_per_class
            }
        }
        
        return metrics
    
    def plot_confusion_matrix(self, cm, save_path=None, normalize=False):
        """Plot confusion matrix"""
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = 'Normalized Confusion Matrix'
        else:
            fmt = 'd'
            title = 'Confusion Matrix'
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, annot=True, fmt=fmt, cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
        )
        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved confusion matrix to {save_path}")
        
        plt.close()
    
    def plot_roc_curves(self, predictions, save_path=None):
        """Plot ROC curves for each class"""
        labels = predictions['labels']
        probs = predictions['probs']
        num_classes = probs.shape[1]
        
        plt.figure(figsize=(12, 8))
        
        # Plot ROC curve for each class
        for i in range(num_classes):
            # One-vs-rest binary labels
            binary_labels = (labels == i).astype(int)
            class_probs = probs[:, i]
            
            fpr, tpr, _ = roc_curve(binary_labels, class_probs)
            auc = roc_auc_score(binary_labels, class_probs)
            
            plt.plot(fpr, tpr, label=f'{self.class_names[i]} (AUC={auc:.3f})', linewidth=2)
        
        # Plot diagonal
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves (One-vs-Rest)', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=9)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved ROC curves to {save_path}")
        
        plt.close()
    
    def plot_confidence_distribution(self, predictions, save_path=None):
        """Plot confidence distribution for correct vs incorrect predictions"""
        preds = predictions['preds']
        labels = predictions['labels']
        confidences = predictions['confidences']
        
        correct_mask = (preds == labels)
        correct_conf = confidences[correct_mask]
        incorrect_conf = confidences[~correct_mask]
        
        plt.figure(figsize=(10, 6))
        
        plt.hist(correct_conf, bins=50, alpha=0.7, label='Correct', color='green', density=True)
        plt.hist(incorrect_conf, bins=50, alpha=0.7, label='Incorrect', color='red', density=True)
        
        plt.xlabel('Confidence', fontsize=12)
        plt.ylabel('Density', fontsize=12)
        plt.title('Confidence Distribution: Correct vs Incorrect Predictions', 
                  fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved confidence distribution to {save_path}")
        
        plt.close()
    
    def generate_report(self, dataloader, save_dir='results', model_name='model'):
        """
        Generate comprehensive evaluation report
        
        Args:
            dataloader: DataLoader for evaluation
            save_dir: Directory to save results
            model_name: Name of the model
        
        Returns:
            dict: All metrics and predictions
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)
        
        print(f"\n{'='*80}")
        print(f"EVALUATING {model_name.upper()}")
        print(f"{'='*80}\n")
        
        # Get predictions
        predictions = self.predict(dataloader)
        
        # Compute metrics
        metrics = self.compute_metrics(predictions)
        
        # Print summary
        print(f"\n📊 Performance Metrics:")
        print(f"  Accuracy:  {metrics['accuracy']*100:.2f}%")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1-Score:  {metrics['f1']:.4f}")
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        print(f"\n🎯 Confidence Statistics:")
        print(f"  Mean confidence: {metrics['mean_confidence']:.4f}")
        print(f"  Std confidence:  {metrics['std_confidence']:.4f}")
        print(f"  Correct predictions confidence:   {metrics['correct_confidence']:.4f}")
        print(f"  Incorrect predictions confidence: {metrics['incorrect_confidence']:.4f}")
        
        # Per-class metrics
        print(f"\n📋 Per-Class Metrics:")
        print(f"  {'Class':<25} {'Precision':<12} {'Recall':<12} {'F1':<12} {'ROC-AUC':<12}")
        print("  " + "-"*73)
        for i, cls in enumerate(self.class_names):
            print(f"  {cls:<25} {metrics['per_class']['precision'][i]:<12.4f} "
                  f"{metrics['per_class']['recall'][i]:<12.4f} "
                  f"{metrics['per_class']['f1'][i]:<12.4f} "
                  f"{metrics['per_class']['roc_auc'][i]:<12.4f}")
        
        # Save metrics as JSON
        metrics_json = {k: v for k, v in metrics.items() if k != 'confusion_matrix'}
        metrics_json['confusion_matrix'] = metrics['confusion_matrix'].tolist()
        
        with open(save_dir / f'{model_name}_metrics.json', 'w') as f:
            json.dump(metrics_json, f, indent=2)
        print(f"\n✓ Saved metrics to {save_dir / f'{model_name}_metrics.json'}")
        
        # Generate plots
        self.plot_confusion_matrix(
            metrics['confusion_matrix'],
            save_path=save_dir / f'{model_name}_confusion_matrix.png'
        )
        
        self.plot_confusion_matrix(
            metrics['confusion_matrix'],
            save_path=save_dir / f'{model_name}_confusion_matrix_normalized.png',
            normalize=True
        )
        
        self.plot_roc_curves(
            predictions,
            save_path=save_dir / f'{model_name}_roc_curves.png'
        )
        
        self.plot_confidence_distribution(
            predictions,
            save_path=save_dir / f'{model_name}_confidence_dist.png'
        )
        
        print(f"\n{'='*80}")
        print(f"EVALUATION COMPLETE")
        print(f"{'='*80}\n")
        
        return {
            'metrics': metrics,
            'predictions': predictions
        }


if __name__ == "__main__":
    print("Evaluation module loaded successfully!")
    print("Use Evaluator class for comprehensive model evaluation.")

"""
OOD (Out-of-Distribution) Analysis Module
Detects overconfidence and analyzes model collapse patterns
"""

import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json


class OODAnalyzer:
    """
    Analyzes model behavior on OOD data
    
    Key metrics:
    1. Confidence comparison (ID vs OOD)
    2. Entropy analysis
    3. ROC degradation
    4. Prediction distribution shift
    """
    
    def __init__(self, model, device='cuda', class_names=None):
        """
        Args:
            model: PyTorch model to analyze
            device: Device to run on
            class_names: List of class names
        """
        self.model = model.to(device)
        self.device = device
        self.class_names = class_names
        self.model.eval()
    
    @torch.no_grad()
    def analyze_loader(self, dataloader, dataset_type='ID'):
        """
        Analyze a dataset (ID or OOD)
        
        Returns:
            dict: Analysis results
        """
        all_logits = []
        all_probs = []
        all_preds = []
        all_confidences = []
        all_entropies = []
        
        for inputs, _ in tqdm(dataloader, desc=f"Analyzing {dataset_type}"):
            inputs = inputs.to(self.device)
            
            # Forward pass
            logits = self.model(inputs)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            confidences = probs.max(dim=1)[0]
            
            # Compute entropy
            entropies = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
            
            all_logits.append(logits.cpu())
            all_probs.append(probs.cpu())
            all_preds.append(preds.cpu())
            all_confidences.append(confidences.cpu())
            all_entropies.append(entropies.cpu())
        
        # Concatenate
        all_logits = torch.cat(all_logits, dim=0).numpy()
        all_probs = torch.cat(all_probs, dim=0).numpy()
        all_preds = torch.cat(all_preds, dim=0).numpy()
        all_confidences = torch.cat(all_confidences, dim=0).numpy()
        all_entropies = torch.cat(all_entropies, dim=0).numpy()
        
        return {
            'logits': all_logits,
            'probs': all_probs,
            'preds': all_preds,
            'confidences': all_confidences,
            'entropies': all_entropies,
            'mean_confidence': all_confidences.mean(),
            'std_confidence': all_confidences.std(),
            'mean_entropy': all_entropies.mean(),
            'std_entropy': all_entropies.std(),
            'max_confidence': all_confidences.max(),
            'min_confidence': all_confidences.min()
        }
    
    def compare_id_ood(self, id_loader, ood_loader):
        """
        Compare ID and OOD behavior
        
        Returns:
            dict: Comparison metrics
        """
        print(f"\n{'='*80}")
        print("OOD ANALYSIS: ID vs OOD Comparison")
        print(f"{'='*80}\n")
        
        # Analyze both datasets
        id_results = self.analyze_loader(id_loader, 'ID')
        ood_results = self.analyze_loader(ood_loader, 'OOD')
        
        # Compute comparison metrics
        confidence_diff = id_results['mean_confidence'] - ood_results['mean_confidence']
        entropy_diff = ood_results['mean_entropy'] - id_results['mean_entropy']
        
        # Overconfidence detection
        # Model is overconfident on OOD if OOD confidence is high
        overconfidence_score = ood_results['mean_confidence']
        
        # Ideal behavior: Low confidence on OOD, High confidence on ID
        calibration_score = id_results['mean_confidence'] - ood_results['mean_confidence']
        
        comparison = {
            'id': id_results,
            'ood': ood_results,
            'confidence_diff': confidence_diff,
            'entropy_diff': entropy_diff,
            'overconfidence_score': overconfidence_score,
            'calibration_score': calibration_score
        }
        
        # Print summary
        print(f"📊 ID Dataset Statistics:")
        print(f"  Mean confidence: {id_results['mean_confidence']:.4f} ± {id_results['std_confidence']:.4f}")
        print(f"  Mean entropy:    {id_results['mean_entropy']:.4f} ± {id_results['std_entropy']:.4f}")
        
        print(f"\n📊 OOD Dataset Statistics:")
        print(f"  Mean confidence: {ood_results['mean_confidence']:.4f} ± {ood_results['std_confidence']:.4f}")
        print(f"  Mean entropy:    {ood_results['mean_entropy']:.4f} ± {ood_results['std_entropy']:.4f}")
        
        print(f"\n🔍 Comparison Metrics:")
        print(f"  Confidence difference (ID - OOD): {confidence_diff:.4f}")
        print(f"  Entropy difference (OOD - ID):    {entropy_diff:.4f}")
        print(f"  Overconfidence score (OOD conf):  {overconfidence_score:.4f}")
        print(f"  Calibration score (ID - OOD):     {calibration_score:.4f}")
        
        # Interpretation
        print(f"\n💡 Interpretation:")
        if calibration_score > 0.1:
            print(f"  ✓ Good calibration: Model is less confident on OOD data")
        elif calibration_score > 0:
            print(f"  ⚠ Moderate calibration: Some uncertainty on OOD data")
        else:
            print(f"  ✗ Poor calibration: Model is overconfident on OOD data")
        
        if overconfidence_score > 0.8:
            print(f"  ✗ High overconfidence: Model assigns high confidence to OOD samples")
        elif overconfidence_score > 0.6:
            print(f"  ⚠ Moderate overconfidence: Model somewhat confident on OOD")
        else:
            print(f"  ✓ Low overconfidence: Model appropriately uncertain on OOD")
        
        return comparison
    
    def plot_confidence_comparison(self, comparison, save_path=None):
        """Plot confidence distributions for ID vs OOD"""
        id_conf = comparison['id']['confidences']
        ood_conf = comparison['ood']['confidences']
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(id_conf, bins=50, alpha=0.7, label='ID', color='blue', density=True)
        axes[0].hist(ood_conf, bins=50, alpha=0.7, label='OOD', color='red', density=True)
        axes[0].axvline(id_conf.mean(), color='blue', linestyle='--', linewidth=2, 
                       label=f'ID mean: {id_conf.mean():.3f}')
        axes[0].axvline(ood_conf.mean(), color='red', linestyle='--', linewidth=2,
                       label=f'OOD mean: {ood_conf.mean():.3f}')
        axes[0].set_xlabel('Confidence', fontsize=12)
        axes[0].set_ylabel('Density', fontsize=12)
        axes[0].set_title('Confidence Distribution: ID vs OOD', fontsize=13, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(alpha=0.3)
        
        # Box plot
        data = [id_conf, ood_conf]
        bp = axes[1].boxplot(data, labels=['ID', 'OOD'], patch_artist=True)
        bp['boxes'][0].set_facecolor('blue')
        bp['boxes'][1].set_facecolor('red')
        axes[1].set_ylabel('Confidence', fontsize=12)
        axes[1].set_title('Confidence Box Plot: ID vs OOD', fontsize=13, fontweight='bold')
        axes[1].grid(alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved confidence comparison to {save_path}")
        
        plt.close()
    
    def plot_entropy_comparison(self, comparison, save_path=None):
        """Plot entropy distributions for ID vs OOD"""
        id_ent = comparison['id']['entropies']
        ood_ent = comparison['ood']['entropies']
        
        plt.figure(figsize=(10, 6))
        
        plt.hist(id_ent, bins=50, alpha=0.7, label='ID', color='blue', density=True)
        plt.hist(ood_ent, bins=50, alpha=0.7, label='OOD', color='red', density=True)
        plt.axvline(id_ent.mean(), color='blue', linestyle='--', linewidth=2,
                   label=f'ID mean: {id_ent.mean():.3f}')
        plt.axvline(ood_ent.mean(), color='red', linestyle='--', linewidth=2,
                   label=f'OOD mean: {ood_ent.mean():.3f}')
        
        plt.xlabel('Entropy', fontsize=12)
        plt.ylabel('Density', fontsize=12)
        plt.title('Entropy Distribution: ID vs OOD', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved entropy comparison to {save_path}")
        
        plt.close()
    
    def plot_prediction_distribution(self, comparison, save_path=None):
        """Plot prediction distribution for OOD data"""
        ood_preds = comparison['ood']['preds']
        
        # Count predictions per class
        unique, counts = np.unique(ood_preds, return_counts=True)
        pred_dist = np.zeros(len(self.class_names))
        pred_dist[unique] = counts
        pred_dist = pred_dist / pred_dist.sum()  # Normalize
        
        plt.figure(figsize=(10, 6))
        
        bars = plt.bar(range(len(self.class_names)), pred_dist, color='coral', alpha=0.8)
        plt.xlabel('Predicted Class', fontsize=12)
        plt.ylabel('Proportion', fontsize=12)
        plt.title('OOD Prediction Distribution (Collapse Pattern)', fontsize=14, fontweight='bold')
        plt.xticks(range(len(self.class_names)), self.class_names, rotation=45, ha='right')
        plt.grid(alpha=0.3, axis='y')
        
        # Highlight dominant class
        max_idx = np.argmax(pred_dist)
        bars[max_idx].set_color('red')
        bars[max_idx].set_alpha(1.0)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved OOD prediction distribution to {save_path}")
        
        plt.close()
        
        # Check for collapse
        max_proportion = pred_dist.max()
        if max_proportion > 0.5:
            print(f"\n⚠ WARNING: OOD Collapse detected!")
            print(f"  {max_proportion*100:.1f}% of OOD samples predicted as '{self.class_names[max_idx]}'")
    
    def generate_ood_report(self, id_loader, ood_loader, save_dir='results/ood', model_name='model'):
        """
        Generate comprehensive OOD analysis report
        
        Args:
            id_loader: DataLoader for ID data
            ood_loader: DataLoader for OOD data
            save_dir: Directory to save results
            model_name: Name of the model
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True, parents=True)
        
        # Compare ID and OOD
        comparison = self.compare_id_ood(id_loader, ood_loader)
        
        # Generate plots
        self.plot_confidence_comparison(
            comparison,
            save_path=save_dir / f'{model_name}_confidence_comparison.png'
        )
        
        self.plot_entropy_comparison(
            comparison,
            save_path=save_dir / f'{model_name}_entropy_comparison.png'
        )
        
        self.plot_prediction_distribution(
            comparison,
            save_path=save_dir / f'{model_name}_ood_collapse.png'
        )
        
        # Save metrics
        metrics = {
            'id_mean_confidence': float(comparison['id']['mean_confidence']),
            'id_std_confidence': float(comparison['id']['std_confidence']),
            'id_mean_entropy': float(comparison['id']['mean_entropy']),
            'ood_mean_confidence': float(comparison['ood']['mean_confidence']),
            'ood_std_confidence': float(comparison['ood']['std_confidence']),
            'ood_mean_entropy': float(comparison['ood']['mean_entropy']),
            'confidence_diff': float(comparison['confidence_diff']),
            'entropy_diff': float(comparison['entropy_diff']),
            'overconfidence_score': float(comparison['overconfidence_score']),
            'calibration_score': float(comparison['calibration_score'])
        }
        
        with open(save_dir / f'{model_name}_ood_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"\n✓ Saved OOD metrics to {save_dir / f'{model_name}_ood_metrics.json'}")
        print(f"\n{'='*80}\n")
        
        return comparison


if __name__ == "__main__":
    print("OOD analysis module loaded successfully!")
    print("Use OODAnalyzer class for OOD detection and analysis.")

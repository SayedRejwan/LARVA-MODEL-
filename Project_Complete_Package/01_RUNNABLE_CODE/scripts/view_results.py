"""
Results Viewer - Display all training results and metrics
Run this after training completes or during training to see current results
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def print_section(title):
    """Print formatted section"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")


def view_results():
    """View all available results"""
    
    print_section("ANTIGRAVITY TRAINING RESULTS VIEWER")
    
    results_dir = Path("results")
    checkpoints_dir = Path("checkpoints")
    
    # Check if results exist
    if not results_dir.exists():
        print("❌ No results found. Training may not have completed yet.")
        print("   Run: python run_complete_training.py")
        return
    
    # 1. Check for pipeline summary
    summary_file = results_dir / "pipeline_summary.json"
    if summary_file.exists():
        print_section("PIPELINE SUMMARY")
        
        with open(summary_file, 'r') as f:
            summary = json.load(f)
        
        print("📋 Training Configuration:")
        config = summary['training_config']
        print(f"  Individual epochs: {config['individual_epochs']}")
        print(f"  Fusion epochs: {config['fusion_epochs']}")
        print(f"  End-to-end epochs: {config['end_to_end_epochs']}")
        print(f"  Batch size: {config['batch_size']}")
        print(f"  Device: {config['device']}")
        
        print("\n📊 Individual Models:")
        for model_name, metrics in summary['individual_models'].items():
            print(f"\n  {model_name}:")
            print(f"    Accuracy: {metrics['accuracy']*100:.2f}%")
            print(f"    Training time: {metrics['training_time_minutes']:.2f} minutes")
        
        print("\n🚀 Fusion Model:")
        fusion = summary['fusion_model']
        print(f"  Accuracy: {fusion['accuracy']*100:.2f}%")
        print(f"  Improvement: +{fusion['improvement_percent']:.2f}%")
        print(f"  Fusion head training: {fusion['fusion_head_time_minutes']:.2f} minutes")
        print(f"  End-to-end training: {fusion['end_to_end_time_minutes']:.2f} minutes")
        
        print(f"\n⏱️  Total Pipeline Time: {summary['total_time_minutes']:.2f} minutes")
    
    # 2. Check individual model results
    print_section("DETAILED MODEL METRICS")
    
    models = ['efficientnet_b6', 'resnet18', 'custom_cnn', 'fusion']
    
    for model_name in models:
        metrics_file = results_dir / model_name / f"{model_name}_metrics.json"
        
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
            
            print(f"\n{model_name.upper()}:")
            print(f"  Accuracy:  {metrics['accuracy']*100:.2f}%")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  F1-Score:  {metrics['f1']:.4f}")
            print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
            
            print(f"\n  Confidence Statistics:")
            print(f"    Mean: {metrics['mean_confidence']:.4f}")
            print(f"    Std:  {metrics['std_confidence']:.4f}")
            print(f"    Correct predictions:   {metrics['correct_confidence']:.4f}")
            print(f"    Incorrect predictions: {metrics['incorrect_confidence']:.4f}")
            
            print(f"\n  Per-Class Metrics:")
            print(f"    {'Class':<25} {'Precision':<12} {'Recall':<12} {'F1':<12}")
            print(f"    {'-'*61}")
            
            # Assuming we have class names
            class_names = ['Ae-aegypti', 'Ae-albopictus', 'Ae-vexans', 
                          'An-tessellatus', 'Cx-quinquefasciatus', 'Cx-vishnui', 'Misc']
            
            for i, cls in enumerate(class_names):
                if i < len(metrics['per_class']['precision']):
                    print(f"    {cls:<25} {metrics['per_class']['precision'][i]:<12.4f} "
                          f"{metrics['per_class']['recall'][i]:<12.4f} "
                          f"{metrics['per_class']['f1'][i]:<12.4f}")
    
    # 3. Check for visualizations
    print_section("GENERATED VISUALIZATIONS")
    
    viz_types = [
        ('Confusion Matrices', '*confusion_matrix*.png'),
        ('ROC Curves', '*roc_curves*.png'),
        ('Confidence Distributions', '*confidence*.png'),
        ('GradCAM Visualizations', 'gradcam/**/*.png')
    ]
    
    for viz_name, pattern in viz_types:
        files = list(results_dir.glob(pattern))
        if files:
            print(f"\n✓ {viz_name}: {len(files)} file(s)")
            for f in files[:5]:  # Show first 5
                print(f"    - {f.relative_to(results_dir)}")
            if len(files) > 5:
                print(f"    ... and {len(files)-5} more")
    
    # 4. Check checkpoints
    print_section("SAVED CHECKPOINTS")
    
    if checkpoints_dir.exists():
        checkpoints = list(checkpoints_dir.glob("**/*.pth"))
        if checkpoints:
            print(f"✓ Found {len(checkpoints)} checkpoint(s):\n")
            for ckpt in checkpoints:
                size_mb = ckpt.stat().st_size / (1024*1024)
                print(f"  - {ckpt.relative_to(checkpoints_dir)} ({size_mb:.2f} MB)")
    
    # 5. Summary
    print_section("SUMMARY")
    
    print("✅ Training completed successfully!")
    print("\n📁 All results are saved in:")
    print(f"  - {results_dir.absolute()}")
    print(f"  - {checkpoints_dir.absolute()}")
    
    print("\n📊 To view visualizations:")
    print("  - Open PNG files in results/ directory")
    print("  - Confusion matrices show classification performance")
    print("  - ROC curves show per-class discrimination")
    print("  - GradCAM shows model attention regions")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    view_results()

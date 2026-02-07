"""
Complete Antigravity Training Pipeline with Detailed Logging
This script runs the full pipeline with reduced epochs for demonstration
"""

import torch
import sys
from pathlib import Path
import json
import time

# Add antigravity to path
sys.path.insert(0, str(Path(__file__).parent))

from antigravity import (
    get_dataloaders, get_dataset_info,
    create_effnet_b6, create_resnet18, get_custom_cnn,
    Trainer, FusionTrainer,
    Evaluator, OODAnalyzer,
    generate_gradcam_samples
)
from antigravity.fusion import FusionModel


def print_section(title):
    """Print formatted section header"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")


def setup_device():
    """Setup compute device"""
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = 'cpu'
        print("⚠ Using CPU (training will be slower)")
    return device


def main():
    """Run complete pipeline"""
    
    print_section("ANTIGRAVITY FUSION SYSTEM - COMPLETE TRAINING PIPELINE")
    
    start_time = time.time()
    
    # Setup
    device = setup_device()
    
    # Load dataset
    print_section("PHASE 0: DATASET LOADING")
    print("Loading dataset...")
    loaders = get_dataloaders(batch_size=32)
    dataset_info = get_dataset_info()
    
    print(f"\n✓ Dataset loaded successfully!")
    print(f"  Train: {dataset_info['train_size']:,} images")
    print(f"  Test:  {dataset_info['test_size']:,} images")
    print(f"  Eval:  {dataset_info['eval_size']:,} images")
    print(f"  Total: {dataset_info['total_size']:,} images")
    print(f"  Classes: {dataset_info['num_classes']}")
    print(f"\n  Class names:")
    for i, cls in enumerate(dataset_info['classes']):
        print(f"    {i}: {cls}")
    
    class_names = dataset_info['classes']
    num_classes = dataset_info['num_classes']
    
    # Configuration
    INDIVIDUAL_EPOCHS = 10  # Reduced for demonstration
    FUSION_EPOCHS = 5
    END_TO_END_EPOCHS = 3
    
    print(f"\n📋 Training Configuration:")
    print(f"  Individual model epochs: {INDIVIDUAL_EPOCHS}")
    print(f"  Fusion head epochs: {FUSION_EPOCHS}")
    print(f"  End-to-end epochs: {END_TO_END_EPOCHS}")
    print(f"  Batch size: 32")
    print(f"  Device: {device}")
    
    # ========================================================================
    # PHASE 1: TRAIN INDIVIDUAL MODELS
    # ========================================================================
    
    print_section("PHASE 1: TRAINING INDIVIDUAL MODELS")
    
    individual_models = {}
    
    # 1. EfficientNet-B6
    print("\n" + "-"*80)
    print("[1/3] TRAINING EFFICIENTNET-B6")
    print("-"*80)
    
    effnet = create_effnet_b6(num_classes=num_classes, pretrained=True)
    effnet_trainer = Trainer(effnet, device=device, model_name='efficientnet_b6')
    
    print(f"\nModel: EfficientNet-B6")
    print(f"  Parameters: {effnet_trainer.model.parameters().__sizeof__():,}")
    print(f"  Pretrained: Yes (ImageNet)")
    print(f"  Training epochs: {INDIVIDUAL_EPOCHS}")
    
    effnet_results = effnet_trainer.train(
        loaders['train'], loaders['test'],
        epochs=INDIVIDUAL_EPOCHS, lr=0.001,
        save_dir='checkpoints/individual'
    )
    individual_models['effnet'] = (effnet, effnet_results)
    
    print(f"\n✓ EfficientNet-B6 Training Complete!")
    print(f"  Best Validation Accuracy: {effnet_results['best_acc']:.2f}%")
    print(f"  Training Time: {effnet_results['training_time']/60:.2f} minutes")
    
    # 2. ResNet-18
    print("\n" + "-"*80)
    print("[2/3] TRAINING RESNET-18")
    print("-"*80)
    
    resnet = create_resnet18(num_classes=num_classes, pretrained=True)
    resnet_trainer = Trainer(resnet, device=device, model_name='resnet18')
    
    print(f"\nModel: ResNet-18")
    print(f"  Pretrained: Yes (ImageNet)")
    print(f"  Training epochs: {INDIVIDUAL_EPOCHS}")
    
    resnet_results = resnet_trainer.train(
        loaders['train'], loaders['test'],
        epochs=INDIVIDUAL_EPOCHS, lr=0.001,
        save_dir='checkpoints/individual'
    )
    individual_models['resnet'] = (resnet, resnet_results)
    
    print(f"\n✓ ResNet-18 Training Complete!")
    print(f"  Best Validation Accuracy: {resnet_results['best_acc']:.2f}%")
    print(f"  Training Time: {resnet_results['training_time']/60:.2f} minutes")
    
    # 3. Custom CNN
    print("\n" + "-"*80)
    print("[3/3] TRAINING CUSTOM CNN")
    print("-"*80)
    
    cnn = get_custom_cnn(num_classes=num_classes, improved=False)
    cnn_trainer = Trainer(cnn, device=device, model_name='custom_cnn')
    
    print(f"\nModel: Custom CNN (from scratch)")
    print(f"  Parameters: {cnn.get_num_params():,}")
    print(f"  Pretrained: No")
    print(f"  Training epochs: {INDIVIDUAL_EPOCHS}")
    
    cnn_results = cnn_trainer.train(
        loaders['train'], loaders['test'],
        epochs=INDIVIDUAL_EPOCHS, lr=0.001,
        save_dir='checkpoints/individual'
    )
    individual_models['cnn'] = (cnn, cnn_results)
    
    print(f"\n✓ Custom CNN Training Complete!")
    print(f"  Best Validation Accuracy: {cnn_results['best_acc']:.2f}%")
    print(f"  Training Time: {cnn_results['training_time']/60:.2f} minutes")
    
    # Individual models summary
    print("\n" + "="*80)
    print("INDIVIDUAL MODELS TRAINING SUMMARY")
    print("="*80)
    print(f"{'Model':<20} {'Best Accuracy':<15} {'Training Time':<15}")
    print("-"*80)
    print(f"{'EfficientNet-B6':<20} {effnet_results['best_acc']:<15.2f} {effnet_results['training_time']/60:<15.2f}")
    print(f"{'ResNet-18':<20} {resnet_results['best_acc']:<15.2f} {resnet_results['training_time']/60:<15.2f}")
    print(f"{'Custom CNN':<20} {cnn_results['best_acc']:<15.2f} {cnn_results['training_time']/60:<15.2f}")
    print("="*80)
    
    # ========================================================================
    # PHASE 2: TRAIN FUSION MODEL
    # ========================================================================
    
    print_section("PHASE 2: TRAINING FUSION MODEL")
    
    # Create fusion model
    print("Creating fusion model...")
    fusion_model = FusionModel(effnet, resnet, cnn, num_classes=num_classes)
    
    print(f"\n✓ Fusion Model Created!")
    print(f"  Total parameters: {fusion_model.get_num_params():,}")
    print(f"  Trainable parameters: {fusion_model.get_trainable_params():,}")
    
    fusion_trainer = FusionTrainer(fusion_model, device=device, model_name='fusion')
    
    # Stage 1: Train fusion head only
    print("\n" + "-"*80)
    print("[Stage 1] TRAINING FUSION HEAD (Individual models frozen)")
    print("-"*80)
    
    fusion_head_results = fusion_trainer.train_fusion_only(
        loaders['train'], loaders['test'],
        epochs=FUSION_EPOCHS, lr=0.001
    )
    
    print(f"\n✓ Fusion Head Training Complete!")
    print(f"  Best Validation Accuracy: {fusion_head_results['best_acc']:.2f}%")
    print(f"  Training Time: {fusion_head_results['training_time']/60:.2f} minutes")
    
    # Stage 2: End-to-end fine-tuning
    print("\n" + "-"*80)
    print("[Stage 2] END-TO-END FINE-TUNING (All models trainable)")
    print("-"*80)
    
    fusion_e2e_results = fusion_trainer.train_end_to_end(
        loaders['train'], loaders['test'],
        epochs=END_TO_END_EPOCHS, lr=0.0001
    )
    
    print(f"\n✓ End-to-End Fine-tuning Complete!")
    print(f"  Best Validation Accuracy: {fusion_e2e_results['best_acc']:.2f}%")
    print(f"  Training Time: {fusion_e2e_results['training_time']/60:.2f} minutes")
    
    # ========================================================================
    # PHASE 3: COMPREHENSIVE EVALUATION
    # ========================================================================
    
    print_section("PHASE 3: COMPREHENSIVE EVALUATION")
    
    eval_results = {}
    
    # Evaluate individual models
    for model_name, (model, _) in individual_models.items():
        print(f"\nEvaluating {model_name}...")
        evaluator = Evaluator(model, device=device, class_names=class_names)
        eval_results[model_name] = evaluator.generate_report(
            loaders['eval'],
            save_dir=f'results/{model_name}',
            model_name=model_name
        )
    
    # Evaluate fusion model
    print(f"\nEvaluating fusion model...")
    fusion_evaluator = Evaluator(fusion_model, device=device, class_names=class_names)
    eval_results['fusion'] = fusion_evaluator.generate_report(
        loaders['eval'],
        save_dir='results/fusion',
        model_name='fusion'
    )
    
    # Comparison summary
    print("\n" + "="*80)
    print("FINAL MODEL COMPARISON")
    print("="*80)
    print(f"{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'ROC-AUC':<12}")
    print("-"*80)
    
    for model_name, result in eval_results.items():
        metrics = result['metrics']
        print(f"{model_name:<20} {metrics['accuracy']*100:<12.2f} "
              f"{metrics['precision']:<12.4f} {metrics['recall']:<12.4f} "
              f"{metrics['f1']:<12.4f} {metrics['roc_auc']:<12.4f}")
    
    print("="*80)
    
    # Calculate improvement
    best_individual_acc = max(
        eval_results['effnet']['metrics']['accuracy'],
        eval_results['resnet']['metrics']['accuracy'],
        eval_results['cnn']['metrics']['accuracy']
    )
    fusion_acc = eval_results['fusion']['metrics']['accuracy']
    improvement = (fusion_acc - best_individual_acc) * 100
    
    print(f"\n📊 Fusion Improvement: +{improvement:.2f}% over best individual model")
    
    # ========================================================================
    # PHASE 4: VISUALIZATIONS
    # ========================================================================
    
    print_section("PHASE 4: GENERATING VISUALIZATIONS")
    
    # Generate GradCAM for each model
    print("\n[1/4] Generating EfficientNet-B6 GradCAM...")
    generate_gradcam_samples(
        effnet, loaders['eval'], class_names,
        num_samples=10, save_dir='results/gradcam/efficientnet',
        model_type='efficientnet', device=device
    )
    
    print("\n[2/4] Generating ResNet-18 GradCAM...")
    generate_gradcam_samples(
        resnet, loaders['eval'], class_names,
        num_samples=10, save_dir='results/gradcam/resnet',
        model_type='resnet', device=device
    )
    
    print("\n[3/4] Generating Custom CNN GradCAM...")
    generate_gradcam_samples(
        cnn, loaders['eval'], class_names,
        num_samples=10, save_dir='results/gradcam/custom_cnn',
        model_type='custom', device=device
    )
    
    print("\n[4/4] All visualizations generated!")
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    
    total_time = time.time() - start_time
    
    print_section("✅ ANTIGRAVITY PIPELINE COMPLETE!")
    
    print(f"📊 Final Results Summary:")
    print(f"\n  Individual Models:")
    print(f"    EfficientNet-B6: {eval_results['effnet']['metrics']['accuracy']*100:.2f}%")
    print(f"    ResNet-18:       {eval_results['resnet']['metrics']['accuracy']*100:.2f}%")
    print(f"    Custom CNN:      {eval_results['cnn']['metrics']['accuracy']*100:.2f}%")
    print(f"\n  Fusion Model:      {eval_results['fusion']['metrics']['accuracy']*100:.2f}%")
    print(f"  Improvement:       +{improvement:.2f}%")
    
    print(f"\n⏱️  Total Pipeline Time: {total_time/60:.2f} minutes ({total_time/3600:.2f} hours)")
    
    print(f"\n📁 Results saved in:")
    print(f"  - checkpoints/individual/  (model weights)")
    print(f"  - results/                 (metrics, plots, visualizations)")
    
    print("\n" + "="*80)
    print("All outputs have been generated successfully!")
    print("="*80 + "\n")
    
    # Save final summary
    summary = {
        'training_config': {
            'individual_epochs': INDIVIDUAL_EPOCHS,
            'fusion_epochs': FUSION_EPOCHS,
            'end_to_end_epochs': END_TO_END_EPOCHS,
            'batch_size': 32,
            'device': device
        },
        'individual_models': {
            'efficientnet_b6': {
                'accuracy': float(eval_results['effnet']['metrics']['accuracy']),
                'training_time_minutes': effnet_results['training_time']/60
            },
            'resnet18': {
                'accuracy': float(eval_results['resnet']['metrics']['accuracy']),
                'training_time_minutes': resnet_results['training_time']/60
            },
            'custom_cnn': {
                'accuracy': float(eval_results['cnn']['metrics']['accuracy']),
                'training_time_minutes': cnn_results['training_time']/60
            }
        },
        'fusion_model': {
            'accuracy': float(eval_results['fusion']['metrics']['accuracy']),
            'improvement_percent': float(improvement),
            'fusion_head_time_minutes': fusion_head_results['training_time']/60,
            'end_to_end_time_minutes': fusion_e2e_results['training_time']/60
        },
        'total_time_minutes': total_time/60
    }
    
    with open('results/pipeline_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("✓ Pipeline summary saved to: results/pipeline_summary.json\n")


if __name__ == "__main__":
    main()

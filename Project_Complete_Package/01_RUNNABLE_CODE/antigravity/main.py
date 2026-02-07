"""
ANTIGRAVITY MAIN SCRIPT
Complete pipeline for fusion model training and evaluation

Workflow:
1. Load dataset
2. Train individual models (EfficientNet-B6, ResNet-18, Custom CNN)
3. Create fusion model
4. Train fusion model
5. Evaluate all models
6. Perform OOD analysis
7. Generate visualizations
"""

import torch
import argparse
from pathlib import Path
import json

from antigravity import (
    get_dataloaders, get_dataset_info,
    create_fusion_model, create_effnet_b6, create_resnet18, get_custom_cnn,
    Trainer, FusionTrainer,
    Evaluator, OODAnalyzer,
    generate_gradcam_samples
)


def setup_device():
    """Setup compute device"""
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = 'cpu'
        print("⚠ Using CPU (training will be slow)")
    return device


def train_individual_models_pipeline(loaders, device, num_classes, epochs=30):
    """
    Train all three individual models
    
    Returns:
        dict: Trained models and their checkpoints
    """
    print("\n" + "="*80)
    print("PHASE 1: TRAINING INDIVIDUAL MODELS")
    print("="*80)
    
    models = {}
    
    # 1. Train EfficientNet-B6
    print("\n[1/3] Training EfficientNet-B6...")
    effnet = create_effnet_b6(num_classes=num_classes, pretrained=True)
    effnet_trainer = Trainer(effnet, device=device, model_name='efficientnet_b6')
    effnet_results = effnet_trainer.train(
        loaders['train'], loaders['test'],
        epochs=epochs, lr=0.001, save_dir='checkpoints/individual'
    )
    models['effnet'] = (effnet, effnet_results)
    
    # 2. Train ResNet-18
    print("\n[2/3] Training ResNet-18...")
    resnet = create_resnet18(num_classes=num_classes, pretrained=True)
    resnet_trainer = Trainer(resnet, device=device, model_name='resnet18')
    resnet_results = resnet_trainer.train(
        loaders['train'], loaders['test'],
        epochs=epochs, lr=0.001, save_dir='checkpoints/individual'
    )
    models['resnet'] = (resnet, resnet_results)
    
    # 3. Train Custom CNN
    print("\n[3/3] Training Custom CNN...")
    cnn = get_custom_cnn(num_classes=num_classes, improved=False)
    cnn_trainer = Trainer(cnn, device=device, model_name='custom_cnn')
    cnn_results = cnn_trainer.train(
        loaders['train'], loaders['test'],
        epochs=epochs, lr=0.001, save_dir='checkpoints/individual'
    )
    models['cnn'] = (cnn, cnn_results)
    
    # Summary
    print("\n" + "="*80)
    print("INDIVIDUAL MODELS TRAINING COMPLETE")
    print("="*80)
    print(f"EfficientNet-B6: {effnet_results['best_acc']:.2f}% accuracy")
    print(f"ResNet-18:       {resnet_results['best_acc']:.2f}% accuracy")
    print(f"Custom CNN:      {cnn_results['best_acc']:.2f}% accuracy")
    print("="*80 + "\n")
    
    return models


def train_fusion_model_pipeline(individual_models, loaders, device, num_classes, 
                                fusion_epochs=20, end_to_end_epochs=10):
    """
    Train fusion model
    
    Args:
        individual_models: Dict of trained individual models
        loaders: Data loaders
        device: Compute device
        num_classes: Number of classes
        fusion_epochs: Epochs for fusion-only training
        end_to_end_epochs: Epochs for end-to-end training
    
    Returns:
        FusionModel: Trained fusion model
    """
    print("\n" + "="*80)
    print("PHASE 2: TRAINING FUSION MODEL")
    print("="*80)
    
    # Create fusion model with trained individual models
    effnet, _ = individual_models['effnet']
    resnet, _ = individual_models['resnet']
    cnn, _ = individual_models['cnn']
    
    from antigravity.fusion import FusionModel
    fusion_model = FusionModel(effnet, resnet, cnn, num_classes=num_classes)
    
    fusion_trainer = FusionTrainer(fusion_model, device=device, model_name='fusion')
    
    # Stage 1: Train fusion head only
    print("\n[Stage 1] Training fusion head only (individual models frozen)...")
    fusion_trainer.train_fusion_only(
        loaders['train'], loaders['test'],
        epochs=fusion_epochs, lr=0.001
    )
    
    # Stage 2: Fine-tune end-to-end
    print("\n[Stage 2] Fine-tuning end-to-end (all models trainable)...")
    fusion_results = fusion_trainer.train_end_to_end(
        loaders['train'], loaders['test'],
        epochs=end_to_end_epochs, lr=0.0001
    )
    
    print("\n" + "="*80)
    print("FUSION MODEL TRAINING COMPLETE")
    print("="*80)
    print(f"Best fusion accuracy: {fusion_results['best_acc']:.2f}%")
    print("="*80 + "\n")
    
    return fusion_model


def evaluate_all_models(individual_models, fusion_model, loaders, device, class_names):
    """
    Evaluate all models comprehensively
    
    Returns:
        dict: Evaluation results for all models
    """
    print("\n" + "="*80)
    print("PHASE 3: COMPREHENSIVE EVALUATION")
    print("="*80)
    
    results = {}
    
    # Evaluate individual models
    for model_name, (model, _) in individual_models.items():
        evaluator = Evaluator(model, device=device, class_names=class_names)
        results[model_name] = evaluator.generate_report(
            loaders['eval'],
            save_dir=f'results/{model_name}',
            model_name=model_name
        )
    
    # Evaluate fusion model
    fusion_evaluator = Evaluator(fusion_model, device=device, class_names=class_names)
    results['fusion'] = fusion_evaluator.generate_report(
        loaders['eval'],
        save_dir='results/fusion',
        model_name='fusion'
    )
    
    # Comparison summary
    print("\n" + "="*80)
    print("MODEL COMPARISON SUMMARY")
    print("="*80)
    print(f"{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'ROC-AUC':<12}")
    print("-"*80)
    
    for model_name, result in results.items():
        metrics = result['metrics']
        print(f"{model_name:<20} {metrics['accuracy']*100:<12.2f} "
              f"{metrics['precision']:<12.4f} {metrics['recall']:<12.4f} "
              f"{metrics['f1']:<12.4f} {metrics['roc_auc']:<12.4f}")
    
    print("="*80 + "\n")
    
    return results


def ood_analysis_pipeline(individual_models, fusion_model, loaders, ood_loader, 
                          device, class_names):
    """
    Perform OOD analysis on all models
    
    Args:
        individual_models: Dict of individual models
        fusion_model: Fusion model
        loaders: Data loaders
        ood_loader: OOD data loader
        device: Compute device
        class_names: List of class names
    
    Returns:
        dict: OOD analysis results
    """
    print("\n" + "="*80)
    print("PHASE 4: OOD ANALYSIS")
    print("="*80)
    
    ood_results = {}
    
    # Analyze individual models
    for model_name, (model, _) in individual_models.items():
        analyzer = OODAnalyzer(model, device=device, class_names=class_names)
        ood_results[model_name] = analyzer.generate_ood_report(
            loaders['eval'], ood_loader,
            save_dir=f'results/ood/{model_name}',
            model_name=model_name
        )
    
    # Analyze fusion model
    fusion_analyzer = OODAnalyzer(fusion_model, device=device, class_names=class_names)
    ood_results['fusion'] = fusion_analyzer.generate_ood_report(
        loaders['eval'], ood_loader,
        save_dir='results/ood/fusion',
        model_name='fusion'
    )
    
    # OOD Comparison
    print("\n" + "="*80)
    print("OOD CALIBRATION COMPARISON")
    print("="*80)
    print(f"{'Model':<20} {'ID Conf':<12} {'OOD Conf':<12} {'Calibration':<12} {'Overconf':<12}")
    print("-"*80)
    
    for model_name, result in ood_results.items():
        print(f"{model_name:<20} {result['id']['mean_confidence']:<12.4f} "
              f"{result['ood']['mean_confidence']:<12.4f} "
              f"{result['calibration_score']:<12.4f} "
              f"{result['overconfidence_score']:<12.4f}")
    
    print("="*80 + "\n")
    
    return ood_results


def generate_visualizations(individual_models, fusion_model, loaders, device, class_names):
    """Generate GradCAM visualizations for all models"""
    print("\n" + "="*80)
    print("PHASE 5: GENERATING VISUALIZATIONS")
    print("="*80)
    
    # EfficientNet GradCAM
    print("\n[1/4] Generating EfficientNet-B6 GradCAM...")
    effnet, _ = individual_models['effnet']
    generate_gradcam_samples(
        effnet, loaders['eval'], class_names,
        num_samples=20, save_dir='results/gradcam/efficientnet',
        model_type='efficientnet', device=device
    )
    
    # ResNet GradCAM
    print("\n[2/4] Generating ResNet-18 GradCAM...")
    resnet, _ = individual_models['resnet']
    generate_gradcam_samples(
        resnet, loaders['eval'], class_names,
        num_samples=20, save_dir='results/gradcam/resnet',
        model_type='resnet', device=device
    )
    
    # Custom CNN GradCAM
    print("\n[3/4] Generating Custom CNN GradCAM...")
    cnn, _ = individual_models['cnn']
    generate_gradcam_samples(
        cnn, loaders['eval'], class_names,
        num_samples=20, save_dir='results/gradcam/custom_cnn',
        model_type='custom', device=device
    )
    
    print("\n✓ Visualization generation complete!")
    print("="*80 + "\n")


def main(args):
    """Main pipeline"""
    print("\n" + "="*80)
    print("ANTIGRAVITY FUSION SYSTEM")
    print("Research-Grade Mosquito Classification")
    print("="*80)
    
    # Setup
    device = setup_device()
    
    # Load dataset
    print("\n📁 Loading dataset...")
    loaders = get_dataloaders(batch_size=args.batch_size)
    dataset_info = get_dataset_info()
    
    print(f"✓ Dataset loaded:")
    print(f"  Train: {dataset_info['train_size']:,} images")
    print(f"  Test:  {dataset_info['test_size']:,} images")
    print(f"  Eval:  {dataset_info['eval_size']:,} images")
    print(f"  Classes: {dataset_info['num_classes']}")
    
    class_names = dataset_info['classes']
    num_classes = dataset_info['num_classes']
    
    # Phase 1: Train individual models
    if not args.skip_individual:
        individual_models = train_individual_models_pipeline(
            loaders, device, num_classes, epochs=args.individual_epochs
        )
    else:
        print("\n⚠ Skipping individual model training (loading from checkpoints)")
        # Load from checkpoints
        individual_models = load_individual_models(device, num_classes)
    
    # Phase 2: Train fusion model
    if not args.skip_fusion:
        fusion_model = train_fusion_model_pipeline(
            individual_models, loaders, device, num_classes,
            fusion_epochs=args.fusion_epochs,
            end_to_end_epochs=args.end_to_end_epochs
        )
    else:
        print("\n⚠ Skipping fusion model training (loading from checkpoint)")
        fusion_model = load_fusion_model(individual_models, device, num_classes)
    
    # Phase 3: Evaluation
    if not args.skip_eval:
        eval_results = evaluate_all_models(
            individual_models, fusion_model, loaders, device, class_names
        )
    
    # Phase 4: OOD Analysis
    if args.ood_path and not args.skip_ood:
        from antigravity import get_ood_loader
        ood_loader = get_ood_loader(args.ood_path, batch_size=args.batch_size)
        ood_results = ood_analysis_pipeline(
            individual_models, fusion_model, loaders, ood_loader, device, class_names
        )
    else:
        print("\n⚠ Skipping OOD analysis (no OOD path provided)")
    
    # Phase 5: Visualizations
    if not args.skip_viz:
        generate_visualizations(
            individual_models, fusion_model, loaders, device, class_names
        )
    
    print("\n" + "="*80)
    print("✅ ANTIGRAVITY PIPELINE COMPLETE!")
    print("="*80)
    print("\n📊 Results saved in:")
    print("  - checkpoints/    (model weights)")
    print("  - results/        (metrics, plots, visualizations)")
    print("\n")


def load_individual_models(device, num_classes):
    """Load individual models from checkpoints"""
    # Implementation for loading checkpoints
    pass


def load_fusion_model(individual_models, device, num_classes):
    """Load fusion model from checkpoint"""
    # Implementation for loading fusion checkpoint
    pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Antigravity Fusion System")
    
    # Training parameters
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--individual-epochs', type=int, default=30, 
                       help='Epochs for individual models')
    parser.add_argument('--fusion-epochs', type=int, default=20,
                       help='Epochs for fusion head training')
    parser.add_argument('--end-to-end-epochs', type=int, default=10,
                       help='Epochs for end-to-end fine-tuning')
    
    # Pipeline control
    parser.add_argument('--skip-individual', action='store_true',
                       help='Skip individual model training')
    parser.add_argument('--skip-fusion', action='store_true',
                       help='Skip fusion model training')
    parser.add_argument('--skip-eval', action='store_true',
                       help='Skip evaluation')
    parser.add_argument('--skip-ood', action='store_true',
                       help='Skip OOD analysis')
    parser.add_argument('--skip-viz', action='store_true',
                       help='Skip visualization generation')
    
    # OOD analysis
    parser.add_argument('--ood-path', type=str, default=None,
                       help='Path to OOD dataset')
    
    args = parser.parse_args()
    
    main(args)

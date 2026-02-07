"""
Quick test script to verify Antigravity installation and setup
"""

import sys
from pathlib import Path

def test_imports():
    """Test if all required packages can be imported"""
    print("="*80)
    print("TESTING ANTIGRAVITY SETUP")
    print("="*80)
    
    print("\n1. Testing core imports...")
    try:
        import torch
        print(f"   ✓ PyTorch {torch.__version__}")
        print(f"     CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"     CUDA version: {torch.version.cuda}")
            print(f"     GPU: {torch.cuda.get_device_name(0)}")
    except ImportError as e:
        print(f"   ✗ PyTorch import failed: {e}")
        return False
    
    try:
        import torchvision
        print(f"   ✓ TorchVision {torchvision.__version__}")
    except ImportError as e:
        print(f"   ✗ TorchVision import failed: {e}")
        return False
    
    try:
        from efficientnet_pytorch import EfficientNet
        print(f"   ✓ EfficientNet-PyTorch")
    except ImportError as e:
        print(f"   ✗ EfficientNet-PyTorch import failed: {e}")
        print(f"     Install with: pip install efficientnet-pytorch")
        return False
    
    print("\n2. Testing scientific packages...")
    packages = [
        ('numpy', 'NumPy'),
        ('sklearn', 'Scikit-learn'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn'),
        ('cv2', 'OpenCV'),
        ('PIL', 'Pillow'),
        ('tqdm', 'tqdm')
    ]
    
    for module, name in packages:
        try:
            __import__(module)
            print(f"   ✓ {name}")
        except ImportError as e:
            print(f"   ✗ {name} import failed: {e}")
            return False
    
    print("\n3. Testing Antigravity modules...")
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        
        from antigravity import dataset
        print(f"   ✓ antigravity.dataset")
        
        from antigravity import cnn
        print(f"   ✓ antigravity.cnn")
        
        from antigravity import fusion
        print(f"   ✓ antigravity.fusion")
        
        from antigravity import train
        print(f"   ✓ antigravity.train")
        
        from antigravity import evaluate
        print(f"   ✓ antigravity.evaluate")
        
        from antigravity import ood
        print(f"   ✓ antigravity.ood")
        
        from antigravity import gradcam
        print(f"   ✓ antigravity.gradcam")
        
    except ImportError as e:
        print(f"   ✗ Antigravity module import failed: {e}")
        return False
    
    return True


def test_dataset():
    """Test dataset loading"""
    print("\n4. Testing dataset...")
    try:
        from antigravity import get_dataset_info
        info = get_dataset_info()
        
        print(f"   ✓ Dataset loaded successfully")
        print(f"     Train: {info['train_size']:,} images")
        print(f"     Test:  {info['test_size']:,} images")
        print(f"     Eval:  {info['eval_size']:,} images")
        print(f"     Classes: {info['num_classes']}")
        print(f"     Class names: {', '.join(info['classes'])}")
        
        return True
    except Exception as e:
        print(f"   ✗ Dataset loading failed: {e}")
        return False


def test_model_creation():
    """Test model creation"""
    print("\n5. Testing model creation...")
    try:
        import torch
        from antigravity import create_effnet_b6, create_resnet18, get_custom_cnn
        
        # Test EfficientNet
        effnet = create_effnet_b6(num_classes=7, pretrained=False)
        print(f"   ✓ EfficientNet-B6 created")
        
        # Test ResNet
        resnet = create_resnet18(num_classes=7, pretrained=False)
        print(f"   ✓ ResNet-18 created")
        
        # Test Custom CNN
        cnn = get_custom_cnn(num_classes=7)
        print(f"   ✓ Custom CNN created")
        
        # Test forward pass
        dummy_input = torch.randn(2, 3, 224, 224)
        
        with torch.no_grad():
            out1 = effnet(dummy_input)
            out2 = resnet(dummy_input)
            out3 = cnn(dummy_input)
        
        print(f"   ✓ Forward pass successful")
        print(f"     EfficientNet output: {out1.shape}")
        print(f"     ResNet output: {out2.shape}")
        print(f"     Custom CNN output: {out3.shape}")
        
        return True
    except Exception as e:
        print(f"   ✗ Model creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_fusion_model():
    """Test fusion model creation"""
    print("\n6. Testing fusion model...")
    try:
        import torch
        from antigravity import create_fusion_model
        
        fusion = create_fusion_model(num_classes=7, custom_cnn_improved=False, freeze_backbone=False)
        print(f"   ✓ Fusion model created")
        print(f"     Total parameters: {fusion.get_num_params():,}")
        print(f"     Trainable parameters: {fusion.get_trainable_params():,}")
        
        # Test forward pass
        dummy_input = torch.randn(2, 3, 224, 224)
        
        with torch.no_grad():
            # Basic forward
            out = fusion(dummy_input)
            print(f"   ✓ Basic forward pass: {out.shape}")
            
            # Individual outputs
            outputs = fusion(dummy_input, return_individual=True)
            print(f"   ✓ Individual outputs:")
            for name, logits in outputs.items():
                print(f"       {name}: {logits.shape}")
            
            # Agreement score
            agreement = fusion.get_agreement_score(dummy_input)
            print(f"   ✓ Agreement analysis:")
            for key, value in agreement.items():
                print(f"       {key}: {value:.3f}")
        
        return True
    except Exception as e:
        print(f"   ✗ Fusion model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "="*80)
    print("ANTIGRAVITY SYSTEM VERIFICATION")
    print("="*80 + "\n")
    
    results = []
    
    # Run tests
    results.append(("Imports", test_imports()))
    results.append(("Dataset", test_dataset()))
    results.append(("Model Creation", test_model_creation()))
    results.append(("Fusion Model", test_fusion_model()))
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:<20} {status}")
    
    all_passed = all(result[1] for result in results)
    
    print("="*80)
    if all_passed:
        print("\n✅ ALL TESTS PASSED - System is ready!")
        print("\nYou can now run:")
        print("  python -m antigravity.main --help")
    else:
        print("\n❌ SOME TESTS FAILED - Please fix errors above")
        print("\nCommon fixes:")
        print("  1. Install missing packages: pip install -r requirements.txt")
        print("  2. Check dataset path in antigravity/dataset.py")
        print("  3. Ensure CUDA is properly installed (if using GPU)")
    print("="*80 + "\n")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

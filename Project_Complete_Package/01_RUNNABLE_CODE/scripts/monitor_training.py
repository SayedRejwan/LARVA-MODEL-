"""
Training Monitor - Displays real-time training progress
Run this in a separate terminal to monitor training progress
"""

import time
import json
from pathlib import Path
import os

def monitor_training():
    """Monitor training progress by checking checkpoint files"""
    
    checkpoints_dir = Path("checkpoints/individual")
    results_dir = Path("results")
    
    print("\n" + "="*80)
    print("ANTIGRAVITY TRAINING MONITOR")
    print("="*80)
    print("\nMonitoring training progress...")
    print("Press Ctrl+C to stop monitoring\n")
    
    last_update = {}
    
    try:
        while True:
            # Check for checkpoint files
            if checkpoints_dir.exists():
                checkpoints = list(checkpoints_dir.glob("*.pth"))
                
                if checkpoints:
                    print(f"\r✓ Found {len(checkpoints)} checkpoint(s)", end="", flush=True)
                    
                    for ckpt in checkpoints:
                        model_name = ckpt.stem.replace("_best", "")
                        mtime = ckpt.stat().st_mtime
                        
                        if model_name not in last_update or mtime > last_update[model_name]:
                            last_update[model_name] = mtime
                            print(f"\n  ✓ {model_name} checkpoint updated")
            
            # Check for results
            if results_dir.exists():
                metrics_files = list(results_dir.glob("**/*_metrics.json"))
                
                if metrics_files:
                    print(f"\n\n📊 Current Results:")
                    print("-"*80)
                    
                    for metrics_file in metrics_files:
                        try:
                            with open(metrics_file, 'r') as f:
                                metrics = json.load(f)
                            
                            model_name = metrics_file.stem.replace("_metrics", "")
                            acc = metrics.get('accuracy', 0) * 100
                            
                            print(f"  {model_name:<20} Accuracy: {acc:.2f}%")
                        except:
                            pass
                    
                    print("-"*80)
            
            time.sleep(10)  # Update every 10 seconds
            
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped.")
        print("="*80 + "\n")


if __name__ == "__main__":
    monitor_training()

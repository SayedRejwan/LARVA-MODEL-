"""
Analyze code.ipynb and compare with Antigravity model
"""

import json
from pathlib import Path

print("\n" + "="*100)
print("ANALYZING code.ipynb")
print("="*100 + "\n")

# Load notebook
with open('code.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}\n")

# Count cell types
cell_types = {}
for cell in nb['cells']:
    cell_type = cell['cell_type']
    cell_types[cell_type] = cell_types.get(cell_type, 0) + 1

print("Cell types:")
for k, v in cell_types.items():
    print(f"  {k}: {v}")

print("\n" + "="*100)
print("EXTRACTING CODE AND RESULTS")
print("="*100 + "\n")

# Extract code cells
code_cells = [cell for cell in nb['cells'] if cell['cell_type'] == 'code']
markdown_cells = [cell for cell in nb['cells'] if cell['cell_type'] == 'markdown']

print(f"Found {len(code_cells)} code cells\n")

# Analyze each code cell
model_info = {
    'models_used': [],
    'accuracy': None,
    'dataset': None,
    'epochs': None,
    'architecture': None
}

all_code = ""
for i, cell in enumerate(code_cells):
    code = ''.join(cell['source'])
    all_code += code + "\n\n"
    
    # Look for model definitions
    if 'EfficientNet' in code or 'efficientnet' in code:
        model_info['models_used'].append('EfficientNet')
    if 'ResNet' in code or 'resnet' in code:
        model_info['models_used'].append('ResNet')
    if 'VGG' in code or 'vgg' in code:
        model_info['models_used'].append('VGG')
    if 'DenseNet' in code or 'densenet' in code:
        model_info['models_used'].append('DenseNet')
    
    # Look for accuracy
    if 'accuracy' in code.lower() or 'acc' in code.lower():
        # Try to find accuracy values
        lines = code.split('\n')
        for line in lines:
            if 'accuracy' in line.lower() or 'acc' in line.lower():
                if any(char.isdigit() for char in line):
                    print(f"  Found accuracy mention: {line.strip()}")

# Save extracted code
with open('extracted_notebook_code.txt', 'w', encoding='utf-8') as f:
    f.write(all_code)

print("\n" + "="*100)
print("CODE SUMMARY")
print("="*100 + "\n")

# Print first 3000 characters of code
print("First part of the code:\n")
print(all_code[:3000])
print("\n... (see extracted_notebook_code.txt for full code)\n")

print("="*100)
print("MODELS DETECTED")
print("="*100 + "\n")

if model_info['models_used']:
    print("Models found in notebook:")
    for model in set(model_info['models_used']):
        print(f"  - {model}")
else:
    print("No specific models detected")

print("\n" + "="*100)
print("COMPARISON WITH ANTIGRAVITY MODEL")
print("="*100 + "\n")

# Load Antigravity results
try:
    with open('results/full_antigravity/efficientnet_b6/efficientnet_b6_metrics.json', 'r') as f:
        antigravity_metrics = json.load(f)
    
    print("ANTIGRAVITY MODEL (Your Current Model):")
    print("-"*100)
    print(f"  Model: EfficientNet-B6")
    print(f"  Accuracy: {antigravity_metrics['accuracy']*100:.2f}%")
    print(f"  Precision: {antigravity_metrics['precision']:.4f}")
    print(f"  Recall: {antigravity_metrics['recall']:.4f}")
    print(f"  F1-Score: {antigravity_metrics['f1_score']:.4f}")
    print(f"  ROC-AUC: {antigravity_metrics['roc_auc']:.4f}")
    print(f"  Classes: {len(antigravity_metrics['class_names'])}")
    print(f"  Dataset: Mosquito species classification")
    
except:
    print("Could not load Antigravity results")

print("\n" + "="*100)
print("\nFull code extracted to: extracted_notebook_code.txt")
print("Review this file to see what the notebook contains\n")

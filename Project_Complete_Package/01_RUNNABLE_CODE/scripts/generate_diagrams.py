"""
Visual Architecture Diagram Generator
Creates a visual representation of the Antigravity fusion architecture
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

def create_architecture_diagram():
    """Create visual diagram of Antigravity architecture"""
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Title
    ax.text(5, 11.5, 'Antigravity Fusion Architecture', 
            fontsize=20, fontweight='bold', ha='center')
    ax.text(5, 11, 'Late Fusion for Robust Classification',
            fontsize=12, ha='center', style='italic', color='gray')
    
    # Input image
    input_box = FancyBboxPatch((4, 9.5), 2, 0.8, 
                               boxstyle="round,pad=0.1", 
                               edgecolor='black', facecolor='lightblue', linewidth=2)
    ax.add_patch(input_box)
    ax.text(5, 9.9, 'Input Image\n224×224×3', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # Three parallel branches
    branches = [
        {'name': 'EfficientNet-B6', 'x': 1, 'color': '#FF6B6B', 'params': '43M', 'type': 'Pretrained'},
        {'name': 'ResNet-18', 'x': 4.5, 'color': '#4ECDC4', 'params': '11M', 'type': 'Pretrained'},
        {'name': 'Custom CNN', 'x': 8, 'color': '#95E1D3', 'params': '100K', 'type': 'From Scratch'}
    ]
    
    for branch in branches:
        # Arrow from input to model
        arrow = FancyArrowPatch((5, 9.5), (branch['x'] + 0.75, 8.5),
                               arrowstyle='->', mutation_scale=20, linewidth=2,
                               color='gray', alpha=0.6)
        ax.add_patch(arrow)
        
        # Model box
        model_box = FancyBboxPatch((branch['x'], 7), 1.5, 1.5,
                                   boxstyle="round,pad=0.1",
                                   edgecolor='black', facecolor=branch['color'],
                                   linewidth=2, alpha=0.7)
        ax.add_patch(model_box)
        ax.text(branch['x'] + 0.75, 8, branch['name'], ha='center', va='center',
                fontsize=9, fontweight='bold')
        ax.text(branch['x'] + 0.75, 7.5, f"{branch['params']}\n{branch['type']}", 
                ha='center', va='center', fontsize=7)
        
        # Logits output
        logits_box = FancyBboxPatch((branch['x'] + 0.25, 5.5), 1, 0.6,
                                    boxstyle="round,pad=0.05",
                                    edgecolor='black', facecolor='lightyellow',
                                    linewidth=1.5)
        ax.add_patch(logits_box)
        ax.text(branch['x'] + 0.75, 5.8, 'Logits (7)', ha='center', va='center',
                fontsize=8)
        
        # Arrow from model to logits
        arrow2 = FancyArrowPatch((branch['x'] + 0.75, 7), (branch['x'] + 0.75, 6.1),
                                arrowstyle='->', mutation_scale=15, linewidth=1.5,
                                color='black')
        ax.add_patch(arrow2)
    
    # Concatenation
    concat_box = FancyBboxPatch((3.5, 4.2), 3, 0.6,
                                boxstyle="round,pad=0.1",
                                edgecolor='black', facecolor='#FFE66D',
                                linewidth=2)
    ax.add_patch(concat_box)
    ax.text(5, 4.5, 'Concatenate → 21-dim vector', ha='center', va='center',
            fontsize=10, fontweight='bold')
    
    # Arrows to concatenation
    for x_pos in [1.75, 5.25, 8.75]:
        arrow = FancyArrowPatch((x_pos, 5.5), (x_pos, 4.8),
                               arrowstyle='->', mutation_scale=15, linewidth=1.5,
                               color='black', linestyle='--')
        ax.add_patch(arrow)
    
    # Fusion Head
    fusion_layers = [
        {'y': 3.2, 'text': 'Linear(21 → 256)', 'color': '#A8E6CF'},
        {'y': 2.4, 'text': 'ReLU + Dropout(0.5)', 'color': '#DCEDC1'},
        {'y': 1.6, 'text': 'Linear(256 → 128)', 'color': '#A8E6CF'},
        {'y': 0.8, 'text': 'ReLU + Dropout(0.3)', 'color': '#DCEDC1'},
    ]
    
    ax.text(5, 3.8, 'Fusion Head (MLP)', ha='center', fontsize=11, 
            fontweight='bold', style='italic')
    
    for layer in fusion_layers:
        box = FancyBboxPatch((3, layer['y']), 4, 0.5,
                            boxstyle="round,pad=0.05",
                            edgecolor='black', facecolor=layer['color'],
                            linewidth=1.5, alpha=0.8)
        ax.add_patch(box)
        ax.text(5, layer['y'] + 0.25, layer['text'], ha='center', va='center',
                fontsize=9)
    
    # Arrow from concat to fusion
    arrow = FancyArrowPatch((5, 4.2), (5, 3.7),
                           arrowstyle='->', mutation_scale=15, linewidth=2,
                           color='black')
    ax.add_patch(arrow)
    
    # Final output
    output_box = FancyBboxPatch((3.5, 0), 3, 0.6,
                                boxstyle="round,pad=0.1",
                                edgecolor='black', facecolor='#FF6B9D',
                                linewidth=2.5)
    ax.add_patch(output_box)
    ax.text(5, 0.3, 'Final Softmax → 7 Classes', ha='center', va='center',
            fontsize=11, fontweight='bold', color='white')
    
    # Arrow to output
    arrow = FancyArrowPatch((5, 0.8), (5, 0.6),
                           arrowstyle='->', mutation_scale=20, linewidth=2.5,
                           color='black')
    ax.add_patch(arrow)
    
    # Legend
    legend_elements = [
        mpatches.Patch(color='#FF6B6B', label='Pretrained (ImageNet)', alpha=0.7),
        mpatches.Patch(color='#95E1D3', label='From Scratch', alpha=0.7),
        mpatches.Patch(color='#FFE66D', label='Concatenation'),
        mpatches.Patch(color='#A8E6CF', label='Fusion Layers'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
    
    # Add annotations
    ax.text(0.2, 6, '🎯 Benefits:', fontsize=10, fontweight='bold')
    benefits = [
        '✓ Preserves individual behavior',
        '✓ Enables ROC analysis',
        '✓ Studies agreement patterns',
        '✓ Detects overconfidence'
    ]
    for i, benefit in enumerate(benefits):
        ax.text(0.2, 5.5 - i*0.4, benefit, fontsize=8)
    
    plt.tight_layout()
    plt.savefig('F:/Larva New model/antigravity_architecture.png', 
                dpi=300, bbox_inches='tight', facecolor='white')
    print("✓ Architecture diagram saved to: antigravity_architecture.png")
    plt.close()


def create_workflow_diagram():
    """Create workflow diagram showing the complete pipeline"""
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 11)
    ax.axis('off')
    
    # Title
    ax.text(5, 10.5, 'Antigravity Training Pipeline', 
            fontsize=18, fontweight='bold', ha='center')
    
    # Phases
    phases = [
        {
            'y': 9, 'title': 'Phase 1: Data Preparation',
            'steps': ['Load dataset (70/20/10 split)', 'Apply augmentation', 'Create DataLoaders'],
            'color': '#E3F2FD'
        },
        {
            'y': 7, 'title': 'Phase 2: Individual Training',
            'steps': ['Train EfficientNet-B6 (30 epochs)', 'Train ResNet-18 (30 epochs)', 
                     'Train Custom CNN (30 epochs)'],
            'color': '#FFF3E0'
        },
        {
            'y': 5, 'title': 'Phase 3: Fusion Training',
            'steps': ['Freeze backbones, train fusion head (20 epochs)', 
                     'Fine-tune end-to-end (10 epochs)'],
            'color': '#F3E5F5'
        },
        {
            'y': 3.5, 'title': 'Phase 4: Evaluation',
            'steps': ['Compute metrics (Acc, ROC-AUC, F1)', 'Generate confusion matrices',
                     'Analyze confidence distributions'],
            'color': '#E8F5E9'
        },
        {
            'y': 1.5, 'title': 'Phase 5: OOD Analysis',
            'steps': ['Compare ID vs OOD confidence', 'Detect overconfidence',
                     'Generate visualizations'],
            'color': '#FCE4EC'
        }
    ]
    
    for i, phase in enumerate(phases):
        # Phase box
        box = FancyBboxPatch((0.5, phase['y'] - 0.3), 9, 1.2,
                            boxstyle="round,pad=0.1",
                            edgecolor='black', facecolor=phase['color'],
                            linewidth=2, alpha=0.8)
        ax.add_patch(box)
        
        # Title
        ax.text(1, phase['y'] + 0.6, phase['title'], 
                fontsize=11, fontweight='bold', va='top')
        
        # Steps
        for j, step in enumerate(phase['steps']):
            ax.text(1.5, phase['y'] + 0.2 - j*0.3, f"• {step}", 
                    fontsize=8, va='top')
        
        # Arrow to next phase
        if i < len(phases) - 1:
            arrow = FancyArrowPatch((5, phase['y'] - 0.3), 
                                   (5, phases[i+1]['y'] + 0.9),
                                   arrowstyle='->', mutation_scale=20, 
                                   linewidth=2, color='black')
            ax.add_patch(arrow)
    
    # Output
    output_box = FancyBboxPatch((2, 0.2), 6, 0.6,
                                boxstyle="round,pad=0.1",
                                edgecolor='black', facecolor='#4CAF50',
                                linewidth=2.5)
    ax.add_patch(output_box)
    ax.text(5, 0.5, '✅ Complete Results: Checkpoints + Metrics + Visualizations', 
            ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    arrow = FancyArrowPatch((5, 1.5), (5, 0.8),
                           arrowstyle='->', mutation_scale=20, linewidth=2.5,
                           color='black')
    ax.add_patch(arrow)
    
    plt.tight_layout()
    plt.savefig('F:/Larva New model/antigravity_workflow.png', 
                dpi=300, bbox_inches='tight', facecolor='white')
    print("✓ Workflow diagram saved to: antigravity_workflow.png")
    plt.close()


if __name__ == "__main__":
    print("\n" + "="*80)
    print("GENERATING ANTIGRAVITY DIAGRAMS")
    print("="*80 + "\n")
    
    create_architecture_diagram()
    create_workflow_diagram()
    
    print("\n✅ All diagrams generated successfully!")
    print("="*80 + "\n")

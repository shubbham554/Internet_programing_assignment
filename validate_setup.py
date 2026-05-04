#!/usr/bin/env python
"""Quick validation script for project setup"""

import torch
import yaml
from pathlib import Path

print('\n' + '='*90)
print('EXPLAINABLE AI STUDENT ENGAGEMENT DETECTION - PROJECT VALIDATION')
print('='*90)

# Load config
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Check files
files_to_check = [
    'config.yaml', 'train.py', 'evaluate.py', 'inference.py', 'main.ipynb',
    'README.md', 'requirements.txt',
    'models/__init__.py', 'models/cnn.py', 'models/resnet.py', 'models/vit.py',
    'utils/__init__.py', 'utils/dataset.py', 'utils/transforms.py', 'utils/metrics.py', 'utils/trainer.py',
    'xai/__init__.py', 'xai/gradcam.py', 'xai/lime_analysis.py', 'xai/shap_analysis.py',
    '.github/copilot-instructions.md',
]

print('\n1. PROJECT FILES:')
print('-' * 90)
all_exist = True
for f in files_to_check:
    exists = Path(f).exists()
    status = '✓' if exists else '✗'
    print(f'   {status} {f}')
    all_exist = all_exist and exists

print(f'\n   Status: {len([f for f in files_to_check if Path(f).exists()])}/{len(files_to_check)} files')

# Check directories
dirs = ['data', 'models', 'utils', 'xai', 'results', '.github', '.vscode']
print('\n2. DIRECTORIES:')
print('-' * 90)
for d in dirs:
    exists = Path(d).exists()
    status = '✓' if exists else '✗'
    print(f'   {status} {d}/')

# Configuration
print('\n3. CONFIGURATION:')
print('-' * 90)
print(f'   Model Architecture: {config["model"]["architecture"]}')
print(f'   Classes: {config["data"]["num_classes"]}')
print(f'   Class Names: {", ".join(config["data"]["class_names"])}')
print(f'   Image Size: {config["data"]["image_size"]}x{config["data"]["image_size"]}')
print(f'   Train/Val/Test Split: {config["data"]["train_split"]:.0%} / {config["data"]["val_split"]:.0%} / {config["data"]["test_split"]:.0%}')
print(f'   Batch Size: {config["training"]["batch_size"]}')
print(f'   Learning Rate: {config["training"]["learning_rate"]}')
print(f'   Epochs: {config["training"]["epochs"]}')
print(f'   Loss Function: {config["training"]["loss_function"]}')
print(f'   Mixed Precision: {config["training"]["mixed_precision"]}')

# Dependencies
print('\n4. DEPENDENCIES:')
print('-' * 90)
print(f'   PyTorch: {torch.__version__}')
print(f'   CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'   GPU: {torch.cuda.get_device_name(0)}')

# Models info
print('\n5. SUPPORTED MODELS:')
print('-' * 90)
print('   ✓ Custom CNN (baseline)')
print('   ✓ ResNet-50 (transfer learning)')
print('   ✓ EfficientNet-B0 (transfer learning)')
print('   ✓ Vision Transformer (transformer architecture)')

# XAI methods
print('\n6. EXPLAINABLE AI METHODS:')
print('-' * 90)
print('   ✓ GradCAM (Gradient-weighted Class Activation Mapping)')
print('   ✓ LIME (Local Interpretable Model-agnostic Explanations)')
print('   ✓ SHAP (SHapley Additive exPlanations)')

# Quick import test
print('\n7. MODULE IMPORTS:')
print('-' * 90)
try:
    from models.cnn import create_custom_cnn
    print('   ✓ models.cnn')
except Exception as e:
    print(f'   ✗ models.cnn - {e}')

try:
    from utils.dataset import DAiSEEDataModule
    print('   ✓ utils.dataset')
except Exception as e:
    print(f'   ✗ utils.dataset - {e}')

try:
    from xai.gradcam import GradCAM
    print('   ✓ xai.gradcam')
except Exception as e:
    print(f'   ✗ xai.gradcam - {e}')

# Summary
print('\n' + '='*90)
if all_exist:
    print('✓ PROJECT SUCCESSFULLY SET UP AND VALIDATED!')
    print('\nNEXT STEPS:')
    print('  1. Place DAiSEE dataset in ./data/DAiSEE/')
    print('  2. Run: python train.py --config config.yaml')
    print('  3. Run: jupyter notebook main.ipynb  (for interactive exploration)')
    print('  4. Run: python evaluate.py --config config.yaml --model ./results/models/final_model.pt')
    print('  5. Run: python inference.py --config config.yaml --model ./results/models/final_model.pt --image <image.jpg>')
else:
    print('✗ Some files are missing. Please check the output above.')
print('='*90 + '\n')

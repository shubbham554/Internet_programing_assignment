# Explainable Student Engagement Detection using Deep Learning with GradCAM, LIME, and SHAP

A comprehensive, publication-grade research project implementing an end-to-end explainable deep learning framework for student engagement/affective state classification from facial images.

## Project Overview

This project develops and compares multiple state-of-the-art Explainable AI (XAI) methods to interpret deep learning model predictions for student engagement detection. The framework includes:

- **Multiple Model Architectures**: Custom CNN, ResNet-50, EfficientNet-B0, Vision Transformer
- **Three XAI Methods**: GradCAM, LIME (Local Interpretable Model-agnostic Explanations), SHAP (SHapley Additive exPlanations)
- **Comprehensive Evaluation**: Accuracy, precision, recall, F1-score, ROC-AUC, Cohen's Kappa, Matthews correlation coefficient
- **Publication-Ready Outputs**: High-resolution visualizations, metrics tables, research-quality figures

## Features

### Data Pipeline
- DAiSEE dataset loading and preprocessing
- Face detection (Haar Cascade / MTCNN)
- Image augmentation (albumentations)
- Handling of class imbalance
- Stratified train/val/test splitting (70/15/15)
- WeightedRandomSampler for imbalanced classes

### Model Training
- Multiple architecture support
- Transfer learning with fine-tuning
- Mixed precision training
- Early stopping
- Learning rate scheduling
- Gradient clipping
- Class weighting and focal loss

### Evaluation Metrics
- Per-class and macro/micro averaged metrics
- Confusion matrix visualization
- ROC and Precision-Recall curves
- Classification reports

### Explainable AI
1. **GradCAM & ScoreCAM**: Visual attention maps
2. **LIME**: Local linear approximations with superpixel segmentation
3. **SHAP**: Shapley value-based explanations

## Project Structure

```
project/
├── data/                          # Dataset directory
├── models/
│   ├── cnn.py                    # Custom CNN architecture
│   ├── resnet.py                 # ResNet-50, EfficientNet-B0
│   └── vit.py                    # Vision Transformer
├── utils/
│   ├── dataset.py                # Data loading and augmentation
│   ├── transforms.py             # Image preprocessing
│   ├── metrics.py                # Evaluation metrics
│   └── trainer.py                # Training loop with early stopping
├── xai/
│   ├── gradcam.py               # GradCAM, ScoreCAM implementations
│   ├── lime_analysis.py         # LIME explainer
│   └── shap_analysis.py         # SHAP explainer
├── train.py                       # Main training script
├── evaluate.py                    # Evaluation script
├── inference.py                   # Inference with XAI visualizations
├── config.yaml                    # Configuration file
├── requirements.txt               # Dependencies
├── main.ipynb                     # Comprehensive Jupyter notebook
└── README.md                      # This file
```

## Installation

### Prerequisites
- Python 3.11+
- CUDA 11.8+ (for GPU acceleration, optional)
- pip or conda

### Setup

1. Clone the repository:
```bash
cd iot_project
```

2. Create virtual environment (recommended):
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### CUDA Setup (Optional but Recommended)
If you have an NVIDIA GPU:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

### 1. Prepare Your Data

Place your DAiSEE dataset in `./data/DAiSEE/` with the following structure:
```
data/DAiSEE/
├── images/              # Student engagement images
└── annotations.csv      # Labels (columns: image_name, label)
```

The CSV should have columns: `image_name`, `label` (0-3 for Engaged, Bored, Confused, Frustrated)

### 2. Configure Settings

Edit `config.yaml` to customize:
- Model architecture
- Hyperparameters
- Data paths
- XAI settings

### 3. Train Model

```bash
python train.py --config config.yaml
```

This will:
- Load and preprocess data
- Train the selected model
- Save checkpoints and final model
- Log training history

### 4. Evaluate Model

```bash
python evaluate.py --config config.yaml --model ./results/models/final_model.pt
```

Generates:
- Confusion matrix
- ROC and PR curves
- Detailed metrics report

### 5. Generate XAI Explanations

```bash
python inference.py --config config.yaml --model ./results/models/final_model.pt --image path/to/image.jpg
```

Creates visualizations for:
- GradCAM attention maps
- LIME superpixel explanations
- SHAP value heatmaps

### 6. Jupyter Notebook

For interactive exploration:
```bash
jupyter notebook main.ipynb
```

The notebook includes:
- Data exploration
- Model training
- Evaluation and visualization
- XAI comparison
- Publication-ready figures

## Configuration

Key `config.yaml` parameters:

```yaml
model:
  architecture: "resnet50"      # cnn, resnet50, efficientnet_b0, vit
  pretrained: true
  freeze_backbone: true

training:
  epochs: 100
  batch_size: 32
  learning_rate: 0.001
  loss_function: "weighted_crossentropy"
  mixed_precision: true         # GPU mixed precision training

xai:
  gradcam:
    smooth: true
    smooth_iterations: 50
  lime:
    num_samples: 1000
    num_superpixels: 50
  shap:
    explainer_type: "gradient"  # or "deep"
```

## Methods & Techniques

### GradCAM (Gradient-weighted Class Activation Mapping)
- Computes importance weights from gradients
- Generates class-specific activation maps
- Supports smoothing for stability
- Lightweight and fast

### LIME (Local Interpretable Model-agnostic Explanations)
- Segments image into superpixels
- Perturbs superpixels systematically
- Fits local linear models
- Model-agnostic and interpretable
- Slower but highly trustworthy

### SHAP (SHapley Additive exPlanations)
- Based on coalition game theory
- Shapley values explain individual predictions
- Theoretically sound explanations
- Two variants: DeepExplainer, GradientExplainer

## Results & Outputs

The framework generates:

### Training Outputs
- `./results/checkpoints/` - Model checkpoints
- `./results/models/final_model.pt` - Trained model
- `./results/logs/training_history.json` - Training metrics

### Evaluation Outputs
- `./results/metrics/` - Classification reports and metrics
- `./results/visualizations/` - Confusion matrix and ROC curves

### XAI Visualizations
- `./results/xai_explanations/` - GradCAM, LIME, SHAP comparisons
- Side-by-side comparisons of all XAI methods
- Heatmaps and overlays

## Model Performance

Expected performance on DAiSEE:
- Accuracy: 75-85% (depending on augmentation and hyperparameters)
- Per-class F1-scores: 0.72-0.82
- ROC-AUC: 0.90+

## Citation

If you use this project, please cite:

```bibtex
@software{engaged_xai_2024,
  title={Explainable Student Engagement Detection using Deep Learning},
  author={Your Name},
  year={2024},
  url={https://github.com/yourrepo/engaged_xai}
}
```

## References

1. Selvaraju, R. R., et al. (2017). "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"
2. Ribeiro, M. T., et al. (2016). "'Why Should I Trust You?': Explaining the Predictions of Any Classifier"
3. Lundberg, S. M., & Lee, S. I. (2017). "A Unified Approach to Interpreting Model Predictions"
4. Kamath, A., et al. (2017). "DAiSEE: A Large-scale Multimodal Benchmark for Intelligent Educational Systems"

## Troubleshooting

### Out of Memory Error
- Reduce `batch_size` in config.yaml
- Reduce `num_workers` in dataloader config
- Enable `mixed_precision: true` for mixed precision training

### Slow Data Loading
- Enable data caching in dataset config
- Increase `num_workers` (4-8 workers recommended)
- Ensure SSD for faster disk I/O

### CUDA Errors
- Verify PyTorch installation: `python -c "import torch; print(torch.cuda.is_available())"`
- Update GPU drivers
- Check CUDA version compatibility

## Future Enhancements

- [ ] Multi-modal learning (emotion recognition, expression analysis)
- [ ] Temporal sequence models (LSTM, attention for video)
- [ ] Uncertainty quantification and calibration
- [ ] Adversarial robustness analysis
- [ ] Domain adaptation for cross-dataset evaluation
- [ ] Real-time inference optimization

## License

MIT License - See LICENSE file for details

## Contact & Support

For questions or issues:
- Open an issue on GitHub
- Check existing documentation

## Acknowledgments

- DAiSEE Dataset creators and contributors
- PyTorch and TorchVision teams
- LIME and SHAP developers
- Contributors and testers

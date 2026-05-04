# Copilot Instructions for Explainable AI Project

## Project Overview
This is a research-grade Explainable AI project for student engagement detection using deep learning with GradCAM, LIME, and SHAP methods. The project includes a complete modular architecture for training, evaluation, and interpretation of neural networks.

## Project Setup Status

- [x] Project structure created
- [x] Core modules implemented (data, models, utilities, XAI)
- [x] Training pipeline configured
- [x] Evaluation metrics implemented
- [x] XAI methods integrated
- [x] Configuration and documentation created

## Key Files and Directories

### Configuration
- `config.yaml` - Central configuration file for all hyperparameters

### Core Modules
- `models/cnn.py` - Custom CNN implementation
- `models/resnet.py` - ResNet-50, EfficientNet-B0 transfer learning
- `models/vit.py` - Vision Transformer model
- `utils/dataset.py` - DAiSEE dataset loader and augmentation
- `utils/transforms.py` - Image preprocessing and augmentation
- `utils/trainer.py` - Training loop with early stopping
- `utils/metrics.py` - Comprehensive evaluation metrics

### XAI Components
- `xai/gradcam.py` - GradCAM and ScoreCAM implementations
- `xai/lime_analysis.py` - LIME explainer for image classification
- `xai/shap_analysis.py` - SHAP explainer (DeepExplainer, GradientExplainer)

### Main Scripts
- `train.py` - Main training script
- `evaluate.py` - Evaluation on test set
- `inference.py` - Inference with XAI visualizations

## Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data
Place DAiSEE dataset in `./data/DAiSEE/` with annotations CSV.

### 3. Configure Project
Edit `config.yaml` for your specific setup (model type, hyperparameters, etc.).

### 4. Train Model
```bash
python train.py --config config.yaml
```

### 5. Evaluate Model
```bash
python evaluate.py --config config.yaml --model ./results/models/final_model.pt
```

### 6. Generate XAI Explanations
```bash
python inference.py --config config.yaml --model ./results/models/final_model.pt --image path/to/image.jpg
```

## Development Guidelines

### Code Style
- Follow PEP 8 conventions
- Use type hints in function signatures
- Include docstrings for all classes and functions
- Add logging for important operations

### Adding New Features
1. Create feature branch
2. Implement with comprehensive docstrings
3. Add logging statements
4. Test with example data
5. Update README if applicable

### XAI Methods
- GradCAM: Fast, visual attention-based
- LIME: Model-agnostic, locally interpretable
- SHAP: Theoretically sound, computationally intensive

## Output Directories

The project creates the following output structure:
```
results/
├── checkpoints/         # Model checkpoints during training
├── models/             # Final trained models
├── logs/               # Training logs and history
├── metrics/            # Evaluation metrics and reports
├── visualizations/     # Training curves, confusion matrices
└── xai_explanations/   # XAI visualizations (GradCAM, LIME, SHAP)
```

## Configuration Best Practices

### For Research (Publication Quality)
- Use `resnet50` or `vit` architecture with pretrained weights
- Enable mixed precision training
- Set `early_stopping.patience` to 20+
- Use `weighted_crossentropy` loss for imbalanced data
- Enable all XAI methods

### For Quick Training/Testing
- Use custom CNN architecture
- Reduce batch size and epochs
- Disable some XAI methods temporarily
- Use dummy dataset if real data unavailable

## Known Limitations

1. SHAP is computationally expensive for large batches
2. LIME requires many perturbations (adjust `num_samples` for speed vs. quality)
3. GradCAM requires careful layer selection for custom architectures
4. Mixed precision may reduce gradient stability slightly

## Next Steps

1. **Notebook Development**: Create comprehensive `main.ipynb` with full pipeline
2. **Data Handling**: Implement actual DAiSEE dataset loading (currently uses dummy data)
3. **Face Detection**: Implement MTCNN or Haar Cascade for face cropping
4. **Hyperparameter Tuning**: Use Optuna or Ray Tune for optimization
5. **Uncertainty Quantification**: Add prediction confidence intervals
6. **Publication Figures**: Generate MSc thesis-quality visualizations

## Important Notes

- The project creates dummy data if the actual DAiSEE CSV is not found
- CUDA is required for efficient training (CPU training is significantly slower)
- Model architectures are compatible with 224x224 images
- All XAI methods require model to be in eval mode

## Useful Commands

### Monitor Training
```bash
tensorboard --logdir ./results/logs
```

### Generate Quick Report
```bash
python evaluate.py --config config.yaml --model ./results/models/final_model.pt --output ./results/final_report
```

### Run on CPU Only
Edit `config.yaml`: set `use_cuda: false`

## Support & Troubleshooting

- Check `config.yaml` for path and parameter issues
- Review logs in `./results/logs/`
- Run with `logging.level: DEBUG` for detailed information
- See README.md for detailed troubleshooting

---
Last Updated: 2024-05-03

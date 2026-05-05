# OLSFED Archive Dataset Integration Summary

## Overview
Successfully integrated the **OLSFED (Online Learning System For Emotional Detection)** dataset from `archive/database-OLSFED/` to replace the DAiSEE dataset in the explainable AI project.

## Dataset Statistics

### OLSFED Class Distribution
```
Confused    (CO): 5,763 images
Disengaged  (DI): 5,652 images  
Happy       (HA): 6,010 images
Neutral     (NE): 7,928 images
Tired       (TR): 5,762 images
──────────────────────────────
TOTAL:          31,115 images
```

### Data Splits (Stratified)
- **Training**: 21,779 images (70%)
- **Validation**: 4,668 images (15%)
- **Testing**: 4,668 images (15%)

> **Note**: Stratified splitting ensures each class maintains proper representation across all splits.

## Configuration Changes

### config.yaml Updates
```yaml
# Previous (DAiSEE)
data:
  dataset_path: "./data/DAiSEE"
  csv_annotations: "./data/DAiSEE/annotations.csv"
  num_classes: 4
  class_names:
    - "Engaged"
    - "Bored"
    - "Confused"
    - "Frustrated"

# Current (OLSFED)
data:
  dataset_path: "./archive/database-OLSFED"
  csv_annotations: null  # Uses class-based folder structure
  num_classes: 5
  class_names:
    - "Confused"
    - "Disengaged"
    - "Happy"
    - "Neutral"
    - "Tired"
```

## New Data Module: OLSFEDDataModule

### File
`utils/olsfed_dataset.py`

### Classes

#### OLSFEDDataset
- Handles class-based folder structure (CO/, DI/, HA/, NE/, TR/)
- Automatic image loading from class directories
- Supports custom transforms and image resizing
- Class-to-index mapping:
  ```python
  CLASS_MAP = {
      'CO': 0,  # Confused
      'DI': 1,  # Disengaged
      'HA': 2,  # Happy
      'NE': 3,  # Neutral
      'TR': 4,  # Tired
  }
  ```

#### OLSFEDDataModule  
- Creates train/val/test splits with stratification
- Provides separate DataLoaders for each split
- Methods:
  - `get_train_loader()` - Returns training DataLoader
  - `get_val_loader()` - Returns validation DataLoader
  - `get_test_loader()` - Returns test DataLoader

### Usage
```python
from utils.olsfed_dataset import OLSFEDDataModule

# Initialize
dm = OLSFEDDataModule(
    data_dir="./archive/database-OLSFED",
    image_size=224,
    batch_size=32,
    train_split=0.70,
    val_split=0.15,
    test_split=0.15
)

# Get dataloaders
train_loader = dm.get_train_loader()
val_loader = dm.get_val_loader()
test_loader = dm.get_test_loader()
```

## Notebook Updates

### Section 2: Data Loading
**Cell #VSC-bd1bb051**
- Changed from: `DAiSEEDataModule`
- Changed to: `OLSFEDDataModule`
- No changes needed to downstream cells (they use generic dataloaders)

### Sections 3-6: Model Training & Evaluation
- **No changes required** - Works with any num_classes value
- Automatically uses 5 classes from config
- Metrics and evaluation scale accordingly

### Section 7: Enhanced LIME & SHAP Analysis  
- **No changes required** - Generic implementation
- Works with archive dataset directly
- Baseline calibration uses training data
- Can generate explanations for all 5 OLSFED classes

## Advantages of OLSFED Dataset

1. **Larger Dataset**: 31,115 images vs typical smaller datasets
2. **Balanced Classes**: More even distribution across 5 emotion categories
3. **Real Engagement Data**: Directly relevant to student engagement detection
4. **5-Class Problem**: More nuanced emotion classification than 4-class
5. **Class-Based Organization**: Simple folder structure, easy to extend

## Running the Pipeline

### 1. Verify Data Loading
```bash
python -c "from utils.olsfed_dataset import OLSFEDDataModule; \
dm = OLSFEDDataModule('./archive/database-OLSFED'); print('Data loaded successfully!')"
```

### 2. Train Model with Archive Data
```bash
# From notebook: Execute sections 1-6 in order
python main.ipynb  # If running as script
# Or open in Jupyter and run cells sequentially
```

### 3. Generate XAI Explanations (Section 7)
- Uses trained model from section 5
- Automatically handles 5-class predictions
- Generates LIME, SHAP, and GradCAM visualizations
- Can specify which class to focus on

## File Structure

```
iot_project/
├── archive/
│   └── database-OLSFED/          # Main dataset
│       ├── CO/  (5,763 images)   # Confused
│       ├── DI/  (5,652 images)   # Disengaged
│       ├── HA/  (6,010 images)   # Happy
│       ├── NE/  (7,928 images)   # Neutral
│       └── TR/  (5,762 images)   # Tired
├── config.yaml                   # Updated with OLSFED paths
├── main.ipynb                    # Updated Section 2
├── utils/
│   ├── olsfed_dataset.py         # New data module (2 classes)
│   ├── dataset.py                # Original DAiSEE module (legacy)
│   ├── trainer.py
│   ├── metrics.py
│   └── transforms.py
├── xai/
│   ├── gradcam.py                # Works with both datasets
│   ├── lime_analysis.py           # Works with both datasets
│   └── shap_analysis.py           # Works with both datasets
└── models/
    ├── cnn.py
    ├── resnet.py
    ├── vit.py
    └── efficientnet.py
```

## Data Validation Test Results

✓ **Module Import**: Successfully imported OLSFEDDataModule  
✓ **Dataset Loading**: All 31,115 images loaded successfully  
✓ **Class Detection**: All 5 classes found with correct counts  
✓ **Data Splits**: Stratified splitting works correctly  
  - Train: 21,779 (70.0%)
  - Val: 4,668 (15.0%)
  - Test: 4,668 (15.0%)
✓ **Batch Loading**: DataLoader successfully creates batches  
✓ **Image Shapes**: Correctly resized to (224, 224, 3)  
✓ **Label Mapping**: All class labels correctly mapped  

## Next Steps

1. **Train Models** - Run training section with archive data
2. **Evaluate** - Generate metrics for 5-class problem
3. **Generate Explanations** - Create LIME/SHAP visualizations for OLSFED classes
4. **Compare Results** - Analyze how XAI methods work with different emotion categories
5. **Create Visualizations** - Generate class distribution and sample images

## Backward Compatibility

The original `utils/dataset.py` (DAiSEEDataModule) is **still available** for reference or comparison:
- Both modules can coexist in the project
- Switch between datasets by changing imports in main.ipynb
- Config file specifies which dataset is active

## Notes

- All class mappings use 2-letter abbreviations from folder names
- Images are automatically resized to 224×224 on load
- RGB conversion ensures 3-channel images for all models
- Stratification preserves class balance in train/val/test splits
- No annotations CSV needed - class determined by folder name

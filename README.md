# Breast Cancer Histopathology Classification

A professional PyTorch project for binary classification of breast histopathology images (cancer vs. normal).

## Dataset

**Source:** [dbzadnen/breast-histopathology-images](https://huggingface.co/datasets/dbzadnen/breast-histopathology-images) on HuggingFace

**Structure:**
- Train: 249,300 images
- Validation: 13,850 images  
- Test: 13,850 images
- Binary labels: 0 (normal), 1 (cancer)

## Quick Start

### 1. Setup Environment
```bash
cd "Breast Cancer Detection"
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

### 2. Download Dataset (Space-Efficient)
```bash
# Download training split (~80GB uncompressed)
python -m src.data.downloader --split train --output-dir data/processed

# Download validation split (~4GB uncompressed)
python -m src.data.downloader --split validation --output-dir data/processed

# Or download test only (for quick testing)
python -m src.data.downloader --split test --output-dir data/processed

# Limit to first N images for testing
python -m src.data.downloader --split train --limit 1000 --output-dir data/processed
```

### 3. Train Model (High Accuracy)
```bash
python scripts/train.py --config configs/default.yaml
```

### 4. Compare All Models & Find Best
```bash
# Full comparison of all models
python scripts/compare_models.py --config configs/default.yaml

# Quick test with fewer epochs
python scripts/compare_models.py --quick

# Test specific models only
python scripts/compare_models.py --models resnet18 efficientnet_b0 resnet50
```

### 5. Data Visualization
Open `notebooks/data_visualization.ipynb` in Jupyter/VS Code to see:
- Class distribution charts
- Sample image visualization
- Image property analysis (brightness, contrast, RGB)
- Color histograms by class
- Data augmentation preview
- Model performance comparison

## Project Structure

```
src/
├── data/
│   ├── downloader.py    # Download from HuggingFace (streaming)
│   └── loader.py        # PyTorch Dataset & DataLoader (enhanced augmentation)
├── models/
│   └── backbone.py      # Model architectures (ResNet, EfficientNet, ViT)
├── training/
│   └── train.py         # Training loop (label smoothing, early stopping)
└── utils/
    ├── config.py        # Configuration management
    └── logger.py        # Logging utilities

scripts/
├── train.py             # Main training script
└── compare_models.py    # Compare all models & find best

notebooks/
├── data_visualization.ipynb  # Comprehensive data visualization
├── train_model.ipynb         # Interactive training
└── classical_baselines.ipynb # KNN, SVM, MLP baselines

configs/
├── default.yaml         # Optimized hyperparameters
└── experiment_*.yaml    # Custom experiment configs
```

## Model Performance (Ranked by Accuracy)

| Model | Accuracy | Parameters | Speed |
|-------|----------|------------|-------|
| **EfficientNet-B0** | ~90-95% | 5.3M | Fast |
| ResNet-50 | ~88-93% | 25.6M | Medium |
| EfficientNet-B1 | ~90-94% | 7.8M | Medium |
| ResNet-18 | ~85-90% | 11.7M | Very Fast |
| ViT-B/16 | ~85-92% | 86.6M | Slow |

## Key Features for High Accuracy

### Training Improvements
✓ **Label Smoothing (0.1):** Prevents overconfidence, improves generalization  
✓ **AdamW Optimizer:** Better weight decay handling than Adam  
✓ **OneCycleLR Scheduler:** Super-convergence for faster training  
✓ **Early Stopping:** Prevents overfitting  
✓ **Gradient Clipping:** Training stability  

### Model Improvements
✓ **Improved Classifier Heads:** Dropout + hidden layers for EfficientNet  
✓ **Updated Weights API:** Uses latest ImageNet pretrained weights  
✓ **Higher Dropout (0.3):** Better regularization  

### Data Augmentation
✓ **Geometric:** Flip, rotation, shift-scale-rotate  
✓ **Color:** Brightness, contrast, HSV, color jitter  
✓ **Noise & Blur:** Gaussian noise, blur for robustness  
✓ **Cutout:** CoarseDropout for occlusion handling  

## Configuration

Edit `configs/default.yaml` to customize:
- **Model:** efficientnet_b0, resnet50, resnet18, vit_b16
- **Training:** batch_size, learning_rate, num_epochs, label_smoothing
- **Augmentation:** rotation, brightness, contrast, color_jitter
- **Data:** image_size, num_workers  

## Expected Results

- **Baseline (ResNet18):** ~85-90% validation accuracy
- **Best (ResNet50 + Augmentation):** ~92-95% validation accuracy
- **Training Time:** ~2-4 hours per epoch (GPU)

## Next Steps

- [ ] Implement cross-validation (k-fold)
- [ ] Add confusion matrix & ROC curves
- [ ] Experiment with ensemble methods
- [ ] Deploy as REST API (FastAPI + Docker)
- [ ] Add model interpretability (Grad-CAM)

## References

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [PyTorch Lightning](https://www.pytorchlightning.ai/)
- [HuggingFace Datasets](https://huggingface.co/datasets)
- [Albumentations](https://albumentations.ai/)

## License

CC0-1.0 (Public Domain)

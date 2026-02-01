#!/usr/bin/env python
"""Main training script."""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import torch

from src.utils import Config, setup_logger
from src.data import get_dataloaders
from src.models import get_model
from src.training import train

logger = setup_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train breast cancer classifier")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        default=None,
        help="Experiment name (overrides config)"
    )
    
    args = parser.parse_args()
    
    # Load config
    config = Config.from_yaml(args.config)
    if args.exp_name:
        config.exp_name = args.exp_name
    
    logger.info(f"Config: {args.config}")
    logger.info(f"Experiment: {config.exp_name}")
    
    # Seed
    torch.manual_seed(config.training.seed)
    
    # Data
    logger.info("Loading data...")
    dataloaders = get_dataloaders(
        data_dir=config.data.data_dir,
        train_split=config.data.train_split,
        val_split=config.data.val_split,
        batch_size=config.training.batch_size,
        num_workers=config.data.num_workers,
        augment=config.augmentation.enabled,
        image_size=config.data.image_size,
    )
    
    # Model
    logger.info(f"Loading model: {config.model.model_name}...")
    model = get_model(
        model_name=config.model.model_name,
        num_classes=config.model.num_classes,
        pretrained=config.model.pretrained,
        dropout_rate=config.model.dropout_rate,
    )
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    logger.info("Starting training...")
    history = train(
        model=model,
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        config=config,
        device=config.training.device,
    )
    
    logger.info("✓ Training complete!")
    
    # Save config
    config_save_path = Path(config.checkpoint_dir) / f"{config.exp_name}_config.yaml"
    config.save(str(config_save_path))
    logger.info(f"Config saved: {config_save_path}")


if __name__ == "__main__":
    main()

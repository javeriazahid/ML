"""Configuration management for the ML pipeline."""
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
import yaml


@dataclass
class DataConfig:
    """Data-related configuration."""
    data_dir: str = "data/processed"
    train_split: str = "train"
    val_split: str = "validation"
    test_split: str = "test"
    image_size: int = 224
    num_workers: int = 4


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    model_name: str = "resnet18"
    num_classes: int = 2
    pretrained: bool = True
    dropout_rate: float = 0.2


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    batch_size: int = 32
    num_epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    seed: int = 42
    device: str = "cuda"  # or "cpu"
    label_smoothing: float = 0.0  # Label smoothing for better generalization
    early_stopping_patience: int = 10  # Stop if no improvement


@dataclass
class AugmentationConfig:
    """Data augmentation configuration."""
    enabled: bool = True
    horizontal_flip: float = 0.5
    vertical_flip: float = 0.5
    rotation: int = 20
    brightness: float = 0.2
    contrast: float = 0.2
    color_jitter: float = 0.0  # Color jitter augmentation
    gaussian_blur: float = 0.0  # Gaussian blur augmentation


@dataclass
class Config:
    """Master configuration combining all subconfigs."""
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    augmentation: AugmentationConfig
    
    # Logging & checkpointing
    log_dir: str = "logs"
    checkpoint_dir: str = "models"
    exp_name: str = "breast_cancer_clf"
    save_interval: int = 5  # Save every N epochs
    
    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load config from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        
        return cls(
            data=DataConfig(**data.get('data', {})),
            model=ModelConfig(**data.get('model', {})),
            training=TrainingConfig(**data.get('training', {})),
            augmentation=AugmentationConfig(**data.get('augmentation', {})),
            **{k: v for k, v in data.items() 
               if k not in ['data', 'model', 'training', 'augmentation']}
        )
    
    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            'data': asdict(self.data),
            'model': asdict(self.model),
            'training': asdict(self.training),
            'augmentation': asdict(self.augmentation),
            'log_dir': self.log_dir,
            'checkpoint_dir': self.checkpoint_dir,
            'exp_name': self.exp_name,
            'save_interval': self.save_interval,
        }
    
    def save(self, path: str) -> None:
        """Save config to YAML file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)


def get_default_config() -> Config:
    """Get default configuration."""
    return Config(
        data=DataConfig(),
        model=ModelConfig(),
        training=TrainingConfig(),
        augmentation=AugmentationConfig(),
    )

"""Training loop with advanced features for high accuracy."""
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
from tqdm import tqdm
from pathlib import Path
from typing import Dict, Tuple, Optional
import numpy as np

from ..utils.logger import setup_logger

logger = setup_logger(__name__)


class EarlyStopping:
    """Early stopping to stop training when validation doesn't improve."""
    
    def __init__(self, patience: int = 5, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, val_score: float) -> bool:
        if self.best_score is None:
            self.best_score = val_score
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.counter = 0
        return self.early_stop


def train_epoch(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer,
    device: str,
    scheduler: Optional[object] = None,
) -> float:
    """Train for one epoch with optional scheduler step per batch."""
    model.train()
    total_loss = 0.0
    
    for images, labels in tqdm(train_loader, desc='Training', leave=False):
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Step scheduler per batch if using OneCycleLR
        if scheduler is not None and isinstance(scheduler, OneCycleLR):
            scheduler.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    return avg_loss


def validate(
    model: nn.Module,
    val_loader,
    criterion: nn.Module,
    device: str,
) -> Tuple[float, float]:
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc='Validating', leave=False):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / len(val_loader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def train(
    model: nn.Module,
    train_loader,
    val_loader,
    config,
    device: str = 'cuda',
) -> Dict:
    """Full training loop with advanced features for high accuracy."""
    
    # Setup directories
    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(config.log_dir).mkdir(parents=True, exist_ok=True)
    
    # Get label smoothing value (default 0.0 if not set)
    label_smoothing = getattr(config.training, 'label_smoothing', 0.0)
    
    # Loss with label smoothing for better generalization
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    # AdamW optimizer (better than Adam for weight decay)
    optimizer = AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        betas=(0.9, 0.999),
    )
    
    # OneCycleLR scheduler for super-convergence
    total_steps = len(train_loader) * config.training.num_epochs
    scheduler = OneCycleLR(
        optimizer,
        max_lr=config.training.learning_rate * 10,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy='cos',
    )
    
    # Early stopping
    early_stopping_patience = getattr(config.training, 'early_stopping_patience', 10)
    early_stopping = EarlyStopping(patience=early_stopping_patience)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'learning_rate': [],
    }
    
    best_val_acc = 0.0
    model = model.to(device)
    
    logger.info(f"Training for {config.training.num_epochs} epochs...")
    logger.info(f"Label smoothing: {label_smoothing}")
    logger.info(f"Early stopping patience: {early_stopping_patience}")
    
    for epoch in range(config.training.num_epochs):
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rate'].append(current_lr)
        
        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, scheduler
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Log
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)
        
        logger.info(
            f"Epoch {epoch+1}/{config.training.num_epochs} | "
            f"LR={current_lr:.2e} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.2f}%"
        )
        
        # Save checkpoint periodically
        if (epoch + 1) % config.save_interval == 0:
            ckpt_path = Path(config.checkpoint_dir) / f"epoch_{epoch+1}.pt"
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_acc,
                'history': history,
            }, ckpt_path)
            logger.info(f"Saved checkpoint: {ckpt_path}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = Path(config.checkpoint_dir) / "best.pt"
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_accuracy': val_acc,
                'config': config.to_dict(),
            }, best_path)
            logger.info(f"✓ New best model! Accuracy: {val_acc:.2f}%")
        
        # Early stopping check
        if early_stopping(val_acc):
            logger.info(f"Early stopping triggered at epoch {epoch+1}")
            break
    
    logger.info(f"\n✓ Training complete! Best val accuracy: {best_val_acc:.2f}%")
    
    return history
